// physics_core.cpp
// Copyright 2025 Asaph Zylbertal & Sam Pink
// Licensed under the Apache License, Version 2.0
//
// Minimal 2D rigid-body engine replacing pymunk for Simfish.
//
// One call to Physics.step() advances a full simulation step (phys_steps_per_sim_step
// substeps), reproducing the former pymunk Space + Python collision callbacks, using
// chipmunk 7's integration and contact-solver scheme:
//
//   per substep:
//     1. integrate positions            p += (v + v_bias)*dt, angle += (w + w_bias)*dt
//     2. "begin" collision handlers     capture, prey touch, predator touch, wall touch
//     3. contacts + solver              chipmunk narrow phase, pre-step, damping v *= damp^dt,
//                                       warm starting, 10 sequential-impulse iterations with
//                                       separate bias velocities for penetration recovery
//     4. prey impulses                  gait swim, touch jump, escape jump
//     5. predator steering / removal
//
// Deliberate difference from pymunk: the fish's tail does not collide with the arena walls
// (mouth and head do). Turns are instantaneous, so near a wall the tail could be swung deep
// into or through it, and pymunk then resolved an ill-posed, solve-order-dependent tug of war
// between head and tail contacts. The tail still collides with prey and the predator.
//
// Contact/arbiter state (begin flags, warm-start impulses, bias velocities) persists
// across calls, as pymunk's did; reset() clears the per-episode part.
//
// Shapes (as in the former pymunk model):
//   fish  : mouth circle r_m at (0,0); head circle r_h at (-r_h,0);
//           tail triangle (-r_h-L,0), (-r_h,-r_h), (-r_h,r_h)       [mass 50, I = m r_h^2 / 2]
//   prey  : circle r_p                                                [mass 1]
//   pred  : circle r_P                                                [mass 150]
//   walls : static segments with radius (arena walls r=5, prey-cloud walls r=1)
// Elasticity is the product of the two shapes' elasticities (fish/prey/predator = 1,
// walls = 0); friction is zero for every pair, so circles never receive torque.
//
// Collision filtering (as in the former _define_collisions):
//   prey  <-> predator           : ignored
//   prey-cloud walls <-> fish/pred: ignored
//   predator <-> arena wall      : predator removed (begin returns False)
//   predator <-> fish shape      : after immunity -> touched_predator, contact ignored
//                                  until separation; before immunity -> elastic contact

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <unordered_map>

namespace py = pybind11;

namespace {

struct V2 { double x, y; };
inline V2 operator+(V2 a, V2 b) { return {a.x + b.x, a.y + b.y}; }
inline V2 operator-(V2 a, V2 b) { return {a.x - b.x, a.y - b.y}; }
inline V2 operator*(V2 a, double s) { return {a.x * s, a.y * s}; }
inline double dot(V2 a, V2 b) { return a.x * b.x + a.y * b.y; }
inline double cross(V2 a, V2 b) { return a.x * b.y - a.y * b.x; }
inline double len(V2 a) { return std::sqrt(dot(a, a)); }
inline V2 rot(V2 v, double c, double s) { return {v.x * c - v.y * s, v.x * s + v.y * c}; }

// xoshiro256** seeded through splitmix64 - fast, reproducible per seed
struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        for (int i = 0; i < 4; ++i) {
            seed += 0x9E3779B97F4A7C15ull;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            s[i] = z ^ (z >> 31);
        }
    }
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    inline double uniform() {
        uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
        return (r >> 11) * 0x1.0p-53;
    }
};

// Velocity / bias-velocity view of a body; inv_m = inv_i = 0 for static bodies.
struct BRef {
    double *vx, *vy, *w, *bx, *by, *bw;
    double inv_m, inv_i;
    double cx, cy;            // centre of mass at contact time
};

// Narrow-phase result: n points from shape A to shape B, p1 on A's surface, p2 on B's surface.
struct Hit { bool hit; V2 n; V2 p1; V2 p2; };
const Hit NOHIT{false, {0, 0}, {0, 0}, {0, 0}};

inline V2 closest_on_segment(V2 a, V2 b, V2 p) {
    V2 ab = b - a; double l2 = dot(ab, ab);
    double t = l2 > 0 ? std::clamp(dot(p - a, ab) / l2, 0.0, 1.0) : 0.0;
    return a + ab * t;
}

// A = segment (a, b) with radius R, B = circle (c, r)  (r = 0 for a polygon vertex)
inline Hit seg_circle(V2 a, V2 b, double R, V2 c, double r) {
    V2 q = closest_on_segment(a, b, c); V2 d = c - q; double dist = len(d);
    if (dist >= R + r) return NOHIT;
    V2 n = dist > 1e-12 ? d * (1.0 / dist) : V2{0, 1};
    return {true, n, q + n * R, c - n * r};
}

inline Hit circle_circle(V2 ca, double ra, V2 cb, double rb) {
    V2 d = cb - ca; double dist = len(d);
    if (dist >= ra + rb) return NOHIT;
    V2 n = dist > 1e-12 ? d * (1.0 / dist) : V2{1, 0};
    return {true, n, ca + n * ra, cb - n * rb};
}

// A = convex CCW triangle, B = circle
inline Hit tri_circle(const V2* v, V2 c, double r) {
    double max_sep = -1e300; int best = 0;
    for (int i = 0; i < 3; ++i) {
        V2 e = v[(i + 1) % 3] - v[i]; double el = len(e);
        V2 n = {e.y / el, -e.x / el};
        double sep = dot(c - v[i], n);
        if (sep > max_sep) { max_sep = sep; best = i; }
    }
    if (max_sep >= r) return NOHIT;
    if (max_sep <= 0) {   // centre inside
        V2 e = v[(best + 1) % 3] - v[best]; double el = len(e);
        V2 n = {e.y / el, -e.x / el};
        return {true, n, c - n * max_sep, c - n * r};
    }
    double bd = 1e300; V2 bq{0, 0};
    for (int i = 0; i < 3; ++i) {
        V2 q = closest_on_segment(v[i], v[(i + 1) % 3], c); double d = len(c - q);
        if (d < bd) { bd = d; bq = q; }
    }
    if (bd >= r) return NOHIT;
    V2 n = (c - bq) * (1.0 / bd);
    return {true, n, bq, c - n * r};
}

// Solver contact (chipmunk cpContact equivalent)
struct Contact {
    BRef a, b; V2 r1, r2, n;
    double n_mass, bias, bounce, jn_acc, jb_acc;
    uint64_t key;             // shape pair + feature, for warm starting
};

// shape ids for contact keys
enum : uint64_t { S_MOUTH = 1, S_HEAD = 2, S_TAIL = 3, S_PRED = 4, S_WALL = 100, S_CLOUD = 1000, S_PREY = 100000 };
inline uint64_t ckey(uint64_t a, uint64_t b, uint64_t f) { return (a << 40) ^ (b << 8) ^ f; }

inline V2 rel_vel(const BRef& a, const BRef& b, V2 r1, V2 r2) {
    return V2{*b.vx - *b.w * r2.y, *b.vy + *b.w * r2.x} - V2{*a.vx - *a.w * r1.y, *a.vy + *a.w * r1.x};
}
inline V2 rel_bias_vel(const BRef& a, const BRef& b, V2 r1, V2 r2) {
    return V2{*b.bx - *b.bw * r2.y, *b.by + *b.bw * r2.x} - V2{*a.bx - *a.bw * r1.y, *a.by + *a.bw * r1.x};
}
inline void apply_imp(BRef& a, BRef& b, V2 r1, V2 r2, V2 j) {
    *a.vx -= j.x * a.inv_m; *a.vy -= j.y * a.inv_m; *a.w -= a.inv_i * cross(r1, j);
    *b.vx += j.x * b.inv_m; *b.vy += j.y * b.inv_m; *b.w += b.inv_i * cross(r2, j);
}
inline void apply_bias_imp(BRef& a, BRef& b, V2 r1, V2 r2, V2 j) {
    *a.bx -= j.x * a.inv_m; *a.by -= j.y * a.inv_m; *a.bw -= a.inv_i * cross(r1, j);
    *b.bx += j.x * b.inv_m; *b.by += j.y * b.inv_m; *b.bw += b.inv_i * cross(r2, j);
}


struct BB { double l, b, r, t; };

}  // namespace

class Physics {
public:
    // geometry / mass / behaviour parameters (fixed for an environment)
    double dt, damp, width, height;
    int nsub;
    double fish_m, fish_i, mouth_r, head_r, tail_len;
    double prey_m, prey_r, prey_jump, prey_escape_p, prey_sensing;
    double pred_m, pred_r, pred_impulse;
    int capture_start, capture_end; double capture_angle;
    bool wall_bounce, test_mode; int immunity_steps;
    double bias_coef, slop;
    std::vector<double> walls;          // arena walls: x1,y1,x2,y2,r

    inline void fish_geometry(double x, double y, double ang, V2& mouth, V2& head, V2* tri) const {
        double c = std::cos(ang), s = std::sin(ang); V2 p{x, y};
        mouth = p; head = p + rot({-head_r, 0}, c, s);
        tri[0] = p + rot({-head_r - tail_len, 0}, c, s);   // CCW, same order as pymunk's hull
        tri[1] = p + rot({-head_r, -head_r}, c, s);
        tri[2] = p + rot({-head_r, head_r}, c, s);
    }
    Physics(py::dict p) {
        auto g = [&](const char* k) { return p[k].cast<double>(); };
        dt = g("dt"); damp = g("damp"); width = g("width"); height = g("height");
        nsub = p["nsub"].cast<int>();
        fish_m = g("fish_mass"); fish_i = g("fish_inertia"); mouth_r = g("mouth_radius");
        head_r = g("head_radius"); tail_len = g("tail_length");
        prey_m = g("prey_mass"); prey_r = g("prey_radius"); prey_jump = g("prey_jump_impulse");
        prey_escape_p = g("prey_escape_p"); prey_sensing = g("prey_sensing_distance");
        pred_m = g("predator_mass"); pred_r = g("predator_radius"); pred_impulse = g("predator_impulse");
        capture_start = p["capture_start"].cast<int>(); capture_end = p["capture_end"].cast<int>();
        capture_angle = g("capture_angle");
        wall_bounce = p["wall_bounce"].cast<bool>(); test_mode = p["test_mode"].cast<bool>();
        immunity_steps = p["immunity_steps"].cast<int>();
        walls = p["walls"].cast<std::vector<double>>();
        for (size_t k = 0; k < walls.size() / 5; ++k) {
            V2 a{walls[5 * k], walls[5 * k + 1]}, b{walls[5 * k + 2], walls[5 * k + 3]};
            V2 d = b - a; double l = len(d); V2 n{-d.y / l, d.x / l};
            if (dot(V2{width / 2, height / 2} - a, n) < 0) n = n * -1.0;
            wall_n.push_back(n.x); wall_n.push_back(n.y);
            double R_ = walls[5 * k + 4];
            wall_bb.push_back({std::min(a.x, b.x) - R_, std::min(a.y, b.y) - R_, std::max(a.x, b.x) + R_, std::max(a.y, b.y) + R_});
        }
        // chipmunk defaults: collisionSlop 0.1, collisionBias (1-0.1)^60
        slop = 0.1; bias_coef = 1.0 - std::pow(std::pow(0.9, 60.0), dt);
    }

    std::vector<Contact> contacts;
    std::vector<double> trace;          // fish state after every substep (debugging, if record_trace)
    bool record_trace = false;
    // contact state that persists across steps (as pymunk arbiters do); cleared by reset()
    bool c_mw[64] = {false};            // mouth <-> arena wall touching (for "begin")
    bool c_pw[64] = {false};            // predator <-> arena wall
    uint8_t c_pf[3] = {0, 0, 0}, ign_pf[3] = {0, 0, 0};   // predator <-> mouth/head/tail, ignored pairs

    void reset() {
        std::fill(std::begin(c_mw), std::end(c_mw), false);
        reset_predator();
        cache.clear(); next_cache.clear();
    }
    void reset_predator() {
        std::fill(std::begin(c_pw), std::end(c_pw), false);
        for (int k = 0; k < 3; ++k) { c_pf[k] = 0; ign_pf[k] = 0; }
    }
    int iterations = 10;
    std::vector<double> wall_n;         // inward unit normal of each arena wall

    std::vector<BB> wall_bb;            // arena wall bounding boxes (including radius), for quick rejection

    // Arena wall k vs circle: chipmunk's segment-circle test (closest point on the segment).
    inline Hit wall_circle(int k, V2 c, double r) const {
        const BB& q = wall_bb[k];
        if (c.x + r <= q.l || c.x - r >= q.r || c.y + r <= q.b || c.y - r >= q.t) return NOHIT;
        const double* w = &walls[5 * k];
        return seg_circle({w[0], w[1]}, {w[2], w[3]}, w[4], c, r);
    }

    // Pre-step a contact (chipmunk cpArbiterPreStep): uses velocities *before* damping for bounce.
    std::unordered_map<uint64_t, double> cache, next_cache;   // accumulated normal impulse per contact

    inline void add_contact(const BRef& A, const BRef& B, const Hit& h, double e, uint64_t key) {
        Contact c;
        c.key = key;
        c.a = A; c.b = B; c.n = h.n;
        c.r1 = h.p1 - V2{A.cx, A.cy}; c.r2 = h.p2 - V2{B.cx, B.cy};
        double dist = dot(h.p2 - h.p1, h.n);                  // < 0 when penetrating
        double rn1 = cross(c.r1, c.n), rn2 = cross(c.r2, c.n);
        double k = A.inv_m + B.inv_m + A.inv_i * rn1 * rn1 + B.inv_i * rn2 * rn2;
        if (k <= 0) return;
        c.n_mass = 1.0 / k;
        c.bias = -bias_coef * std::min(0.0, dist + slop) / dt;
        c.bounce = dot(rel_vel(A, B, c.r1, c.r2), c.n) * e;
        c.jn_acc = 0; c.jb_acc = 0;
        contacts.push_back(c);
    }

    // Warm start (chipmunk cpArbiterApplyCachedImpulse): re-apply last substep's impulse of
    // contacts that persist.
    inline void warm_start() {
        for (auto& c : contacts) {
            auto it = cache.find(c.key);
            if (it == cache.end()) continue;
            c.jn_acc = it->second;
            apply_imp(c.a, c.b, c.r1, c.r2, c.n * c.jn_acc);
        }
    }

    // Sequential impulses (chipmunk cpArbiterApplyImpulse, frictionless)
    inline void solve() {
        for (int it = 0; it < iterations; ++it) {
            for (auto& c : contacts) {
                double vbn = dot(rel_bias_vel(c.a, c.b, c.r1, c.r2), c.n);
                double jbn = (c.bias - vbn) * c.n_mass;
                double jb_old = c.jb_acc; c.jb_acc = std::max(jb_old + jbn, 0.0);
                apply_bias_imp(c.a, c.b, c.r1, c.r2, c.n * (c.jb_acc - jb_old));

                double vrn = dot(rel_vel(c.a, c.b, c.r1, c.r2), c.n);
                double jn = -(c.bounce + vrn) * c.n_mass;
                double jn_old = c.jn_acc; c.jn_acc = std::max(jn_old + jn, 0.0);
                apply_imp(c.a, c.b, c.r1, c.r2, c.n * (c.jn_acc - jn_old));
            }
        }
        next_cache.clear();
        for (auto& c : contacts) next_cache[c.key] = c.jn_acc;
        std::swap(cache, next_cache);
    }

    // fish_state: [x, y, vx, vy, angle, w, bias_vx, bias_vy, bias_w]   (in/out)
    // prey_pos (N,2), prey_vel (N,2)                (in/out)
    // prey_angle (N,)                               (in; already includes this step's turn)
    // prey_alive (N,) uint8                          (in/out; captured prey set to 0)
    // prey_imp_first/rest (N,): gait impulse for substep 0 / substeps 1..
    // prey_bias (N,2): bias velocities (in/out); prey_flags (N,3) uint8: touching mouth/head/tail (in/out)
    // prey_ids (N,) int64: persistent prey identifiers (keys for warm starting)
    // pred_state: same layout as fish_state (in/out), pred_alive, pred_fresh (new predator), pred_target (2,)
    // cloud_walls (M*5,) flat x1,y1,x2,y2,r          (prey only)
    py::dict step(py::array_t<double> fish_state,
                  py::array_t<double> prey_pos, py::array_t<double> prey_vel,
                  py::array_t<double> prey_angle, py::array_t<uint8_t> prey_alive,
                  py::array_t<double> prey_imp_first, py::array_t<double> prey_imp_rest,
                  py::array_t<double> prey_bias, py::array_t<uint8_t> prey_flags, py::array_t<int64_t> prey_ids,
                  py::array_t<double> pred_state, bool pred_alive_in, bool pred_fresh, py::array_t<double> pred_target,
                  py::array_t<double> cloud_walls, bool making_capture, int num_steps, uint64_t seed) {
        double* F = fish_state.mutable_data();
        const int N = (int)prey_angle.shape(0);
        double* PP = prey_pos.mutable_data(); double* PV = prey_vel.mutable_data();
        const double* PA = prey_angle.data(); uint8_t* alive = prey_alive.mutable_data();
        const double* imp0 = prey_imp_first.data(); const double* imp1 = prey_imp_rest.data();
        double* D = pred_state.mutable_data(); const double* T = pred_target.data();
        const double* CW = cloud_walls.data(); const int ncw = (int)(cloud_walls.size() / 5);
        double* pb = prey_bias.mutable_data(); uint8_t* PF = prey_flags.mutable_data();
        const int64_t* PID = prey_ids.data();
        if (fish_state.size() < 9 || pred_state.size() < 9) throw std::runtime_error("state arrays need 9 entries");
        if (pred_fresh || !pred_alive_in) reset_predator();
        const int nw = (int)(walls.size() / 5);

        trace.clear();
        Rng rng(seed);
        bool pred_alive = pred_alive_in;

        int n_captured = 0; bool touched_predator = false, pred_removed = false, pred_at_target = false;
        bool touched_edge_this_step = false;

        // bias velocities (chipmunk v_bias / w_bias), consumed by the next position integration
        double* fb = &F[6]; double* db = &D[6];
        std::vector<double> pw(N, 0.0), pwb(N, 0.0);   // prey angular velocity (always 0)
        double zero_w = 0.0, zero_wb = 0.0, sv[6] = {0, 0, 0, 0, 0, 0};
        auto fish_ref = [&]() { return BRef{&F[2], &F[3], &F[5], &fb[0], &fb[1], &fb[2], 1.0 / fish_m, 1.0 / fish_i, F[0], F[1]}; };
        auto pred_ref = [&]() { return BRef{&D[2], &D[3], &zero_w, &db[0], &db[1], &zero_wb, 1.0 / pred_m, 0.0, D[0], D[1]}; };
        auto prey_ref = [&](int i) { return BRef{&PV[2*i], &PV[2*i+1], &pw[i], &pb[2*i], &pb[2*i+1], &pwb[i], 1.0 / prey_m, 0.0, PP[2*i], PP[2*i+1]}; };
        auto static_ref = [&]() { for (double& x : sv) x = 0; return BRef{&sv[0], &sv[1], &sv[2], &sv[3], &sv[4], &sv[5], 0.0, 0.0, 0.0, 0.0}; };
        std::vector<int> touches(N, 0);
        std::vector<uint8_t> in_range(N, 0);
        std::vector<double> pc(N), ps(N);
        for (int i = 0; i < N; ++i) { pc[i] = std::cos(PA[i]); ps[i] = std::sin(PA[i]); }
        std::vector<int> order(N);                          // prey sorted by x (sweep and prune)
        for (int i = 0; i < N; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return PP[2 * a] < PP[2 * b]; });

        auto wall_seg = [&](const double* w, V2& a, V2& b, double& r) { a = {w[0], w[1]}; b = {w[2], w[3]}; r = w[4]; };

        for (int ms = 0; ms < nsub; ++ms) {
            const bool capture_possible = making_capture && capture_start <= ms && ms <= capture_end;

            // ---- 1. integrate positions ------------------------------------------------
            F[0] += (F[2] + fb[0]) * dt; F[1] += (F[3] + fb[1]) * dt; F[4] += (F[5] + fb[2]) * dt;
            fb[0] = fb[1] = fb[2] = 0;
            for (int i = 0; i < N; ++i) if (alive[i]) {
                PP[2*i] += (PV[2*i] + pb[2*i]) * dt; PP[2*i+1] += (PV[2*i+1] + pb[2*i+1]) * dt;
                pb[2*i] = pb[2*i+1] = 0;
            }
            if (pred_alive) { D[0] += (D[2] + db[0]) * dt; D[1] += (D[3] + db[1]) * dt; db[0] = db[1] = 0; }

            // fish shapes in world coordinates
            auto fish_shapes = [&](V2& mouth, V2& head, V2* tri) { fish_geometry(F[0], F[1], F[4], mouth, head, tri); };
            V2 mouth, head, tri[3];
            fish_shapes(mouth, head, tri);

            // ---- 2. begin handlers -----------------------------------------------------
            // mouth <-> arena walls
            for (int k = 0; k < nw; ++k) {
                bool hit = wall_circle(k, mouth, mouth_r).hit;
                if (hit && !c_mw[k]) {
                    if (wall_bounce) {
                        double x = F[0], y = F[1], off = 40 + head_r + tail_len;
                        if (x < 40) x = off; else if (x > width - 40) x = width - off;
                        if (y < 40) y = off; else if (y > height - 40) y = height - off;
                        F[0] = x; F[1] = y; F[2] = 0; F[3] = 0;
                        F[4] += (F[4] < M_PI) ? M_PI : -M_PI;
                    } else {
                        double x = F[0], y = F[1];
                        const double LB = 8, RS = 10;
                        if (x < LB) x = RS; else if (x > width - (LB - 1)) x = width - (RS - 1);
                        if (y < LB) y = RS; else if (y > height - (LB - 1)) y = height - (RS - 1);
                        F[2] = 0; F[3] = 0; F[0] = x; F[1] = y;
                        touched_edge_this_step = true;
                    }
                    fish_shapes(mouth, head, tri);
                }
                c_mw[k] = hit;
            }
            // prey <-> mouth / head / tail
            bool consumed_now = false;
            for (int i = 0; i < N; ++i) {
                if (!alive[i]) continue;
                V2 c{PP[2*i], PP[2*i+1]};
                double reach = mouth_r + head_r * 2 + tail_len + prey_r + 1.0;
                if (std::fabs(c.x - F[0]) > reach || std::fabs(c.y - F[1]) > reach) {
                    PF[3*i] = PF[3*i+1] = PF[3*i+2] = 0; continue;
                }
                bool hm = circle_circle(mouth, mouth_r, c, prey_r).hit;
                if (hm && !PF[3*i]) {
                    bool valid = false;
                    if (capture_possible) {
                        double raw = std::atan2(c.y - F[1], c.x - F[0]) - F[4];
                        double diff = std::atan2(std::sin(raw), std::cos(raw));
                        valid = std::fabs(diff) < capture_angle;
                    }
                    if (valid) { alive[i] = 0; ++n_captured; consumed_now = true; PF[3*i] = PF[3*i+1] = PF[3*i+2] = 0; continue; }
                    touches[i] += 1;
                }
                PF[3*i] = hm;
                bool hh = circle_circle(head, head_r, c, prey_r).hit;
                if (hh && !PF[3*i+1]) touches[i] += 1;
                PF[3*i+1] = hh;
                bool ht = tri_circle(tri, c, prey_r).hit;
                if (ht && !PF[3*i+2]) touches[i] += 1;
                PF[3*i+2] = ht;
            }
            // predator <-> fish, predator <-> walls
            if (pred_alive) {
                V2 pc_{D[0], D[1]};
                Hit cs[3] = {circle_circle(mouth, mouth_r, pc_, pred_r), circle_circle(head, head_r, pc_, pred_r),
                                 tri_circle(tri, pc_, pred_r)};
                for (int s = 0; s < 3 && pred_alive; ++s) {
                    if (cs[s].hit && !c_pf[s]) {
                        if (test_mode) { pred_alive = false; pred_removed = true; }
                        if (num_steps > immunity_steps) { touched_predator = true; ign_pf[s] = 1; }
                    }
                    c_pf[s] = cs[s].hit;
                    if (!cs[s].hit) ign_pf[s] = 0;
                }
                for (int k = 0; k < nw && pred_alive; ++k) {
                    bool hit = wall_circle(k, pc_, pred_r).hit;
                    if (hit && !c_pw[k]) { pred_alive = false; pred_removed = true; }
                    c_pw[k] = hit;
                }
            }

            // ---- 3. contacts (pre-step), damping, impulse solver --------------------------
            contacts.clear();
            fish_shapes(mouth, head, tri);
            BRef fr = fish_ref(), wr = static_ref();
            // fish <-> arena walls (e = 0). Only mouth and head collide with walls; the tail
            // passes through them (see header).
            for (int k = 0; k < nw; ++k) {
                Hit h = wall_circle(k, mouth, mouth_r); if (h.hit) add_contact(wr, fr, h, 0.0, ckey(S_WALL + k, S_MOUTH, 0));
                h = wall_circle(k, head, head_r);       if (h.hit) add_contact(wr, fr, h, 0.0, ckey(S_WALL + k, S_HEAD, 0));
            }
            for (int i = 0; i < N; ++i) {
                if (!alive[i]) continue;
                V2 c{PP[2*i], PP[2*i+1]};
                BRef pr_ = prey_ref(i);
                for (int k = 0; k < nw; ++k) {                   // prey <-> arena walls (e = 0)
                    Hit h = wall_circle(k, c, prey_r); if (h.hit) add_contact(wr, pr_, h, 0.0, ckey(S_WALL + k, S_PREY + (uint64_t)PID[i], 0));
                }
                for (int k = 0; k < ncw; ++k) {                  // prey <-> cloud walls (e = 0)
                    V2 a, b; double r; wall_seg(&CW[5 * k], a, b, r);
                    Hit h = seg_circle(a, b, r, c, prey_r); if (h.hit) add_contact(wr, pr_, h, 0.0, ckey(S_CLOUD + k, S_PREY + (uint64_t)PID[i], 0));
                }
                if (PF[3*i]) { Hit h = circle_circle(mouth, mouth_r, c, prey_r); if (h.hit) add_contact(fr, pr_, h, 1.0, ckey(S_MOUTH, S_PREY + (uint64_t)PID[i], 0)); }
                if (PF[3*i+1])  { Hit h = circle_circle(head, head_r, c, prey_r);   if (h.hit) add_contact(fr, pr_, h, 1.0, ckey(S_HEAD, S_PREY + (uint64_t)PID[i], 0)); }
                if (PF[3*i+2])  { Hit h = tri_circle(tri, c, prey_r);               if (h.hit) add_contact(fr, pr_, h, 1.0, ckey(S_TAIL, S_PREY + (uint64_t)PID[i], 0)); }
            }
            // prey <-> prey (e = 1), sweep along x with insertion-sorted order
            for (int a = 1; a < N; ++a) {
                int v = order[a], b = a - 1;
                while (b >= 0 && PP[2 * order[b]] > PP[2 * v]) { order[b + 1] = order[b]; --b; }
                order[b + 1] = v;
            }
            for (int a = 0; a < N; ++a) {
                int i = order[a]; if (!alive[i]) continue;
                for (int b = a + 1; b < N; ++b) {
                    int j = order[b];
                    if (PP[2 * j] - PP[2 * i] >= 2 * prey_r) break;
                    if (!alive[j]) continue;
                    Hit h = circle_circle({PP[2*i], PP[2*i+1]}, prey_r, {PP[2*j], PP[2*j+1]}, prey_r);
                    if (h.hit) add_contact(prey_ref(i), prey_ref(j), h, 1.0, ckey(S_PREY + (uint64_t)std::min(PID[i], PID[j]), S_PREY + (uint64_t)std::max(PID[i], PID[j]), 0));
                }
            }
            if (pred_alive) {                                   // predator <-> fish (e = 1) unless ignored
                V2 pc_{D[0], D[1]};
                Hit hs[3] = {circle_circle(mouth, mouth_r, pc_, pred_r), circle_circle(head, head_r, pc_, pred_r),
                             tri_circle(tri, pc_, pred_r)};
                for (int k = 0; k < 3; ++k) if (hs[k].hit && !ign_pf[k]) {
                    add_contact(fr, pred_ref(), hs[k], 1.0, ckey(S_PRED, (uint64_t)k + 1, 0));
                }
            }

            F[2] *= damp; F[3] *= damp; F[5] *= damp;          // integrate velocities (damping)
            for (int i = 0; i < N; ++i) if (alive[i]) { PV[2*i] *= damp; PV[2*i+1] *= damp; }
            if (pred_alive) { D[2] *= damp; D[3] *= damp; }

            warm_start();
            solve();

            if (record_trace) {
                for (int q = 0; q < 6; ++q) trace.push_back(F[q]);
                trace.push_back((double)contacts.size());
            }

            // ---- 5. prey impulses (former _move_prey) ------------------------------------
            if (ms == 0) {
                for (int i = 0; i < N; ++i) {
                    double dx = PP[2*i] - F[0], dy = PP[2*i+1] - F[1];
                    in_range[i] = std::sqrt(dx * dx + dy * dy) < prey_sensing;
                }
            }
            for (int i = 0; i < N; ++i) {
                if (!alive[i]) { touches[i] = 0; continue; }
                double imp = (ms == 0) ? imp0[i] : imp1[i];
                if (!consumed_now) imp += prey_jump * touches[i];
                touches[i] = 0;
                if (in_range[i] && rng.uniform() < prey_escape_p) imp += prey_jump;
                if (imp != 0.0) { PV[2*i] += pc[i] * imp / prey_m; PV[2*i+1] += ps[i] * imp / prey_m; }
            }

            // ---- 6. predator (former _move_predator) --------------------------------------
            if (pred_alive) {
                bool at_target = std::nearbyint(D[0]) == std::nearbyint(T[0]) && std::nearbyint(D[1]) == std::nearbyint(T[1]);
                bool outside = D[0] < 0 || D[0] > width || D[1] < 0 || D[1] > height;
                if (at_target || outside) {
                    pred_alive = false; pred_removed = true; pred_at_target = pred_at_target || at_target;
                } else {
                    D[4] = M_PI / 2 - std::atan2(T[0] - D[0], T[1] - D[1]);
                    D[2] += std::cos(D[4]) * pred_impulse / pred_m;
                    D[3] += std::sin(D[4]) * pred_impulse / pred_m;
                }
            }
        }

        py::dict out;
        out["n_captured"] = n_captured;
        out["touched_predator"] = touched_predator;
        out["predator_removed"] = pred_removed;
        out["predator_at_target"] = pred_at_target;
        out["touched_edge_this_step"] = touched_edge_this_step;
        return out;
    }
};

PYBIND11_MODULE(physics_core, m) {
    m.doc() = "Minimal 2D physics for Simfish (replaces pymunk)";
    py::class_<Physics>(m, "Physics")
        .def(py::init<py::dict>())
        .def("step", &Physics::step)
        .def_readonly("trace", &Physics::trace)
        .def_readwrite("record_trace", &Physics::record_trace)
        .def("reset", &Physics::reset);
}
