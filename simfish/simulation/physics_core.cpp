// physics_core.cpp
// Copyright 2025 Asaph Zylbertal & Sam Pink
// Licensed under the Apache License, Version 2.0
//
// Minimal 2D rigid-body engine replacing pymunk for Simfish.
//
// One call to Physics.step() advances a full simulation step (phys_steps_per_sim_step
// substeps), reproducing the former pymunk Space + Python collision callbacks. The aim is
// to behave like pymunk (chipmunk 7), not merely plausibly, so the same scheme is used:
//
//   per substep:
//     1. integrate positions            p += (v + v_bias)*dt, angle += (w + w_bias)*dt
//     2. broadphase                     port of chipmunk's dynamic bounding-box tree; its
//                                       depth-first leaf order fixes the solve order below
//     3. "begin" collision handlers     capture, prey touch, predator touch, wall touch
//     4. contacts + solver              chipmunk narrow phase (incl. its polygon-segment
//                                       contact clipping), pre-step, damping v *= damp^dt,
//                                       warm starting, 10 sequential-impulse iterations with
//                                       separate bias velocities for penetration recovery
//     5. prey impulses                  gait swim, touch jump, escape jump
//     6. predator steering / removal
//
// Contact/arbiter state (begin flags, warm-start impulses, bias velocities, the tree) persists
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
    int rank, sub;            // emission order (depth-first leaf rank; static pairs before dynamic)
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


// ---------------------------------------------------------------------------------------
// Port of chipmunk's dynamic bounding-box tree (cpBBTree) and of the iteration order of
// its leaf hash set (cpHashSet). The solver is order dependent when the fish is wedged
// against a wall (head and tail contacts push in opposite directions and 10 Gauss-Seidel
// iterations do not converge), and chipmunk solves arbiters in the order in which the
// tree reports colliding pairs (depth-first over the dynamic tree). Reproducing the tree
// reproduces that order and therefore pymunk's behaviour at walls.
// ---------------------------------------------------------------------------------------
struct BB { double l, b, r, t; };
inline BB bb_merge(const BB& a, const BB& b) { return {std::min(a.l, b.l), std::min(a.b, b.b), std::max(a.r, b.r), std::max(a.t, b.t)}; }
inline double bb_area(const BB& a) { return (a.r - a.l) * (a.t - a.b); }
inline double bb_merged_area(const BB& a, const BB& b) {
    return (std::max(a.r, b.r) - std::min(a.l, b.l)) * (std::max(a.t, b.t) - std::min(a.b, b.b));
}
inline double bb_proximity(const BB& a, const BB& b) { return std::fabs(a.l + a.r - b.l - b.r) + std::fabs(a.b + a.t - b.b - b.t); }
inline bool bb_contains(const BB& a, const BB& b) { return a.l <= b.l && a.r >= b.r && a.b <= b.b && a.t >= b.t; }
inline BB fat_bb(const BB& bb, double vx, double vy) {          // cpBBTree GetBB with velocity func
    double x = (bb.r - bb.l) * 0.1, y = (bb.t - bb.b) * 0.1;
    vx *= 0.1; vy *= 0.1;
    return {bb.l + std::min(-x, vx), bb.b + std::min(-y, vy), bb.r + std::max(x, vx), bb.t + std::max(y, vy)};
}

class BBTree {
public:
    struct Node { BB bb; int A = -1, B = -1, parent = -1; int64_t obj = -1; int aux = 0; };   // obj >= 0 for leaves; aux: caller's index
    std::vector<Node> nodes; std::vector<int> free_nodes;
    int root = -1;
    std::unordered_map<int64_t, int> leaf_of;                  // shape id -> leaf node
    // cpHashSet emulation (only the iteration order matters)
    struct Bin { int64_t hash; int next; };
    std::vector<Bin> bins; std::vector<int> free_bins; std::vector<int> table; int entries = 0;
    std::vector<int> leaf_node;                                // bin -> leaf node
    static int next_prime(int n) {
        static const int primes[] = {5, 13, 23, 47, 97, 193, 389, 769, 1543, 3079, 6151, 12289, 24593, 49157,
                                     98317, 196613, 393241, 786433, 1572869, 3145739, 6291469, 12582917};
        for (int p : primes) if (n <= p) return p;
        return primes[21];
    }
    BBTree() { table.assign(next_prime(0), -1); }

    bool has(int64_t id) const { return leaf_of.count(id) > 0; }

    int node_new(int a, int b) {
        int n; if (!free_nodes.empty()) { n = free_nodes.back(); free_nodes.pop_back(); nodes[n] = Node(); }
        else { n = (int)nodes.size(); nodes.emplace_back(); }
        nodes[n].A = a; nodes[n].B = b; nodes[a].parent = n; nodes[b].parent = n;
        nodes[n].bb = bb_merge(nodes[a].bb, nodes[b].bb); nodes[n].parent = -1;
        return n;
    }
    void set_A(int n, int v) { nodes[n].A = v; nodes[v].parent = n; }
    void set_B(int n, int v) { nodes[n].B = v; nodes[v].parent = n; }
    int other(int n, int c) const { return nodes[n].A == c ? nodes[n].B : nodes[n].A; }

    int subtree_insert(int sub, int leaf) {
        if (sub < 0) return leaf;
        if (nodes[sub].obj >= 0) return node_new(leaf, sub);
        const BB &a = nodes[nodes[sub].A].bb, &b = nodes[nodes[sub].B].bb, &l = nodes[leaf].bb;
        double cost_a = bb_area(b) + bb_merged_area(a, l);
        double cost_b = bb_area(a) + bb_merged_area(b, l);
        if (cost_a == cost_b) { cost_a = bb_proximity(a, l); cost_b = bb_proximity(b, l); }
        if (cost_b < cost_a) set_B(sub, subtree_insert(nodes[sub].B, leaf));
        else set_A(sub, subtree_insert(nodes[sub].A, leaf));
        nodes[sub].bb = bb_merge(nodes[sub].bb, nodes[leaf].bb);
        return sub;
    }
    void replace_child(int parent, int child, int value) {
        if (nodes[parent].A == child) { free_nodes.push_back(child); set_A(parent, value); }
        else { free_nodes.push_back(child); set_B(parent, value); }
        for (int n = parent; n >= 0; n = nodes[n].parent) nodes[n].bb = bb_merge(nodes[nodes[n].A].bb, nodes[nodes[n].B].bb);
    }
    int subtree_remove(int sub, int leaf) {
        if (leaf == sub) return -1;
        int parent = nodes[leaf].parent;
        if (parent == sub) {
            int o = other(sub, leaf); nodes[o].parent = nodes[sub].parent; free_nodes.push_back(sub); return o;
        }
        replace_child(nodes[parent].parent, parent, other(parent, leaf));
        return sub;
    }

    void hs_insert(int64_t h, int node) {
        int b; if (!free_bins.empty()) { b = free_bins.back(); free_bins.pop_back(); } else { b = (int)bins.size(); bins.emplace_back(); leaf_node.push_back(-1); }
        leaf_node[b] = node;
        size_t idx = (uint64_t)h % table.size();
        bins[b] = {h, table[idx]}; table[idx] = b; ++entries;
        if (entries >= (int)table.size()) {                       // cpHashSetResize
            std::vector<int> nt(next_prime((int)table.size() + 1), -1);
            for (size_t i = 0; i < table.size(); ++i)
                for (int x = table[i]; x >= 0;) { int nx = bins[x].next; size_t j = (uint64_t)bins[x].hash % nt.size(); bins[x].next = nt[j]; nt[j] = x; x = nx; }
            table.swap(nt);
        }
    }
    void hs_remove(int64_t h) {
        size_t idx = (uint64_t)h % table.size();
        for (int* p = &table[idx]; *p >= 0; p = &bins[*p].next)
            if (bins[*p].hash == h) { int x = *p; *p = bins[x].next; free_bins.push_back(x); --entries; return; }
    }

    void insert(int64_t id, const BB& bb, double vx, double vy) {
        int n; if (!free_nodes.empty()) { n = free_nodes.back(); free_nodes.pop_back(); nodes[n] = Node(); }
        else { n = (int)nodes.size(); nodes.emplace_back(); }
        nodes[n].obj = id; nodes[n].bb = fat_bb(bb, vx, vy);
        hs_insert(id, n);
        leaf_of[id] = n;
        root = subtree_insert(root, n); nodes[root].parent = -1;
    }
    void remove(int64_t id) {
        auto it = leaf_of.find(id); if (it == leaf_of.end()) return;
        int n = it->second; hs_remove(id); leaf_of.erase(it);
        root = subtree_remove(root, n); if (root >= 0) nodes[root].parent = -1;
        free_nodes.push_back(n);
    }
    // cpBBTreeReindexQuery, first half: update leaves in hash-set order. bb_of(id, bb, vx, vy).
    template <class F> void reindex(F bb_of) {
        for (size_t i = 0; i < table.size(); ++i)
            for (int x = table[i]; x >= 0; x = bins[x].next) {
                int n = leaf_node[x];
                BB bb; double vx, vy; bb_of(nodes[n].aux, bb, vx, vy);
                if (!bb_contains(nodes[n].bb, bb)) {
                    nodes[n].bb = fat_bb(bb, vx, vy);
                    root = subtree_remove(root, n); if (root >= 0) nodes[root].parent = -1;
                    root = subtree_insert(root, n); nodes[root].parent = -1;
                }
            }
    }
    // depth-first leaf order (MarkSubtree)
    void order(std::vector<int>& out) const {
        out.clear(); if (root < 0) return;
        std::vector<int> st{root};
        while (!st.empty()) {
            int n = st.back(); st.pop_back();
            if (nodes[n].obj >= 0) { out.push_back(nodes[n].aux); continue; }
            st.push_back(nodes[n].B); st.push_back(nodes[n].A);
        }
    }
};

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
    static inline BB circle_bb(V2 c, double r) { return {c.x - r, c.y - r, c.x + r, c.y + r}; }
    static inline BB tri_bb(const V2* v) {
        return {std::min({v[0].x, v[1].x, v[2].x}), std::min({v[0].y, v[1].y, v[2].y}),
                std::max({v[0].x, v[1].x, v[2].x}), std::max({v[0].y, v[1].y, v[2].y})};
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
        {   // the fish shapes enter the tree at env construction, body at the origin, at rest
            V2 m, h, tri[3]; fish_geometry(0, 0, 0, m, h, tri);
            tree.insert(ID_MOUTH, circle_bb(m, mouth_r), 0, 0);
            tree.insert(ID_HEAD, circle_bb(h, head_r), 0, 0);
            tree.insert(ID_TAIL, tri_bb(tri), 0, 0);
        }
        // chipmunk defaults: collisionSlop 0.1, collisionBias (1-0.1)^60
        slop = 0.1; bias_coef = 1.0 - std::pow(std::pow(0.9, 60.0), dt);
    }

    std::vector<Contact> contacts;
    BBTree tree;                         // dynamic shapes (fish shapes, prey, predator), as in chipmunk
    std::vector<int> dfs;
    int cur_rank = 0, cur_sub = 0;       // emission order for contacts being added
    static constexpr int64_t ID_MOUTH = 0, ID_HEAD = 1, ID_TAIL = 2;   // chipmunk shape ids of the fish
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

    // Arena wall k (thick segment) vs the tail triangle: separating-axis test returning the
    // minimum-penetration normal and up to two contacts, like chipmunk's GJK/EPA manifold.
    // Note: when a sharp turn swings the tail right through the wall, the minimum translation
    // can point *out* of the arena; this reproduces pymunk (the mouth-wall handler and
    // _bring_fish_in_bounds then return the fish to the arena).
    inline int wall_tri(int k, const V2* v, Hit* out, int* feat) const {
        const BB& q = wall_bb[k]; BB tb = tri_bb(v);
        if (tb.r <= q.l || tb.l >= q.r || tb.t <= q.b || tb.b >= q.t) return 0;
        const double* w = &walls[5 * k];
        V2 a{w[0], w[1]}, b{w[2], w[3]}; double R = w[4];
        V2 nw{wall_n[2 * k], wall_n[2 * k + 1]};
        V2 axes[8]; int na = 0;
        axes[na++] = nw; axes[na++] = nw * -1.0;
        for (int i = 0; i < 3; ++i) {
            V2 e = v[(i + 1) % 3] - v[i]; double el = len(e); V2 en{e.y / el, -e.x / el};
            axes[na++] = en; axes[na++] = en * -1.0;
        }
        double best_sep = -1e300; V2 u{0, 0}; double best_maxA = 0;
        for (int i = 0; i < na; ++i) {
            double maxA = std::max(dot(a, axes[i]), dot(b, axes[i])) + R;
            double minB = std::min({dot(v[0], axes[i]), dot(v[1], axes[i]), dot(v[2], axes[i])});
            double sep = minB - maxA;
            if (sep > best_sep) { best_sep = sep; u = axes[i]; best_maxA = maxA; }
        }
        if (best_sep >= 0) return 0;
        V2 n = u;
        // --- chipmunk ContactPoints(SupportEdgeForSegment(seg, n), SupportEdgeForPoly(poly, -n)) ---
        // segment support edge (radius R)
        V2 sd = b - a; double sl = len(sd); V2 tn{sd.y / sl, -sd.x / sl};   // chipmunk seg->tn = rperp(b - a)
        V2 e1a = a, e1b = b; int h1a = 0, h1b = 1;
        if (!(dot(tn, n) > 0.0)) { e1a = b; e1b = a; h1a = 1; h1b = 0; }
        // polygon support edge in direction -n (radius 0)
        V2 mn = n * -1.0;
        int i1 = 0; double best = dot(v[0], mn);
        for (int i = 1; i < 3; ++i) { double d = dot(v[i], mn); if (d > best) { best = d; i1 = i; } }
        int i0 = (i1 + 2) % 3, i2 = (i1 + 1) % 3;
        auto plane_n = [&](int i) { V2 e = v[i] - v[(i + 2) % 3]; double l = len(e); return V2{e.y / l, -e.x / l}; };
        V2 e2a, e2b; int h2a, h2b;
        if (dot(mn, plane_n(i1)) > dot(mn, plane_n(i2))) { e2a = v[i0]; e2b = v[i1]; h2a = i0; h2b = i1; }
        else { e2a = v[i1]; e2b = v[i2]; h2a = i1; h2b = i2; }
        double d1a = cross(e1a, n), d1b = cross(e1b, n), d2a = cross(e2a, n), d2b = cross(e2b, n);
        double den1 = 1.0 / (d1b - d1a + 1e-300), den2 = 1.0 / (d2b - d2a + 1e-300);
        auto lerp = [](V2 p, V2 q, double t) { return p * (1 - t) + q * t; };
        auto c01 = [](double t) { return std::clamp(t, 0.0, 1.0); };
        int nc = 0;
        {
            V2 p1 = n * R + lerp(e1a, e1b, c01((d2b - d1a) * den1));
            V2 p2 = lerp(e2a, e2b, c01((d1a - d2a) * den2));
            if (dot(p2 - p1, n) <= 0.0) { out[nc] = Hit{true, n, p1, p2}; feat[nc++] = h1a * 8 + h2b; }
        }
        {
            V2 p1 = n * R + lerp(e1a, e1b, c01((d2a - d1a) * den1));
            V2 p2 = lerp(e2a, e2b, c01((d1b - d2a) * den2));
            if (dot(p2 - p1, n) <= 0.0) { out[nc] = Hit{true, n, p1, p2}; feat[nc++] = h1b * 8 + h2a; }
        }
        return nc;
    }

    // Debug helper: contacts between arena wall k and the tail of a fish at (x, y, angle).
    py::list debug_wall_tail(int k, double x, double y, double ang) const {
        double c = std::cos(ang), s = std::sin(ang); V2 p{x, y}; V2 tri[3];
        tri[0] = p + rot({-head_r - tail_len, 0}, c, s); tri[1] = p + rot({-head_r, -head_r}, c, s);
        tri[2] = p + rot({-head_r, head_r}, c, s);
        Hit h[2]; int f[2]; int n = wall_tri(k, tri, h, f); py::list out;
        for (int i = 0; i < n; ++i) out.append(py::make_tuple(h[i].n.x, h[i].n.y, h[i].p1.x, h[i].p1.y, h[i].p2.x, h[i].p2.y));
        return out;
    }

    // Pre-step a contact (chipmunk cpArbiterPreStep): uses velocities *before* damping for bounce.
    std::unordered_map<uint64_t, double> cache, next_cache;   // accumulated normal impulse per contact

    inline void add_contact(const BRef& A, const BRef& B, const Hit& h, double e, uint64_t key) {
        Contact c;
        c.key = key; c.rank = cur_rank; c.sub = cur_sub;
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
                  py::array_t<int64_t> prey_shape_ids,
                  py::array_t<double> pred_state, bool pred_alive_in, bool pred_fresh, int64_t pred_shape_id,
                  py::array_t<double> pred_target,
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
        const int64_t* SID = prey_shape_ids.data();
        if (fish_state.size() < 9 || pred_state.size() < 9) throw std::runtime_error("state arrays need 9 entries");
        if (pred_fresh || !pred_alive_in) reset_predator();
        const int nw = (int)(walls.size() / 5);

        trace.clear();
        Rng rng(seed);
        bool pred_alive = pred_alive_in;

        // --- keep the broadphase tree in sync with prey / predator added or removed since last call
        std::unordered_map<int64_t, int> prey_idx;
        for (int i = 0; i < N; ++i) prey_idx[SID[i]] = i;
        {
            std::vector<int64_t> gone;
            for (auto& kv : tree.leaf_of) {
                int64_t id = kv.first;
                if (id == ID_MOUTH || id == ID_HEAD || id == ID_TAIL) continue;
                if (pred_alive && id == pred_shape_id) continue;
                if (!prey_idx.count(id)) gone.push_back(id);
            }
            std::sort(gone.begin(), gone.end());
            for (int64_t id : gone) tree.remove(id);
            std::vector<std::pair<int64_t, int>> fresh;
            for (int i = 0; i < N; ++i) if (!tree.has(SID[i])) fresh.push_back({SID[i], i});
            if (pred_alive && !tree.has(pred_shape_id)) fresh.push_back({pred_shape_id, -1});
            std::sort(fresh.begin(), fresh.end());
            for (auto& f : fresh) {
                if (f.second >= 0) { int i = f.second; tree.insert(f.first, circle_bb({PP[2*i], PP[2*i+1]}, prey_r), PV[2*i], PV[2*i+1]); }
                else tree.insert(f.first, circle_bb({D[0], D[1]}, pred_r), D[2], D[3]);
            }
        }
        // leaf aux index for this call: prey index i >= 0, fish mouth/head/tail -1/-2/-3, predator -4
        tree.nodes[tree.leaf_of[ID_MOUTH]].aux = -1; tree.nodes[tree.leaf_of[ID_HEAD]].aux = -2;
        tree.nodes[tree.leaf_of[ID_TAIL]].aux = -3;
        for (int i = 0; i < N; ++i) tree.nodes[tree.leaf_of[SID[i]]].aux = i;
        if (pred_alive) tree.nodes[tree.leaf_of[pred_shape_id]].aux = -4;
        int rank_fish[3] = {0, 0, 0}, rank_pred = 0;
        std::vector<int> rank_prey(N, 0);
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
        std::vector<int> touches(N, 0), captured_now;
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

            // broadphase: update the tree (chipmunk cpBBTreeReindexQuery) and get the leaf order
            tree.reindex([&](int a, BB& bb, double& vx, double& vy) {
                if (a >= 0) { bb = circle_bb({PP[2*a], PP[2*a+1]}, prey_r); vx = PV[2*a]; vy = PV[2*a+1]; }
                else if (a == -1) { bb = circle_bb(mouth, mouth_r); vx = F[2]; vy = F[3]; }
                else if (a == -2) { bb = circle_bb(head, head_r); vx = F[2]; vy = F[3]; }
                else if (a == -3) { bb = tri_bb(tri); vx = F[2]; vy = F[3]; }
                else { bb = circle_bb({D[0], D[1]}, pred_r); vx = D[2]; vy = D[3]; }
            });
            tree.order(dfs);
            for (int r = 0; r < (int)dfs.size(); ++r) {
                int a = dfs[r];
                if (a >= 0) rank_prey[a] = r; else if (a == -4) rank_pred = r; else rank_fish[-1 - a] = r;
            }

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
                    if (valid) { alive[i] = 0; ++n_captured; consumed_now = true; captured_now.push_back(i); PF[3*i] = PF[3*i+1] = PF[3*i+2] = 0; continue; }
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
            // Contacts are tagged with the depth-first rank of the leaf at which chipmunk reports
            // the pair (the dynamic leaf for static pairs, the later leaf for dynamic pairs) and
            // stable-sorted by it below, giving chipmunk's solve order.
            cur_sub = 0;
            for (int k = 0; k < nw; ++k) {                       // fish <-> arena walls (e = 0)
                cur_rank = rank_fish[ID_TAIL];
                Hit th[2]; int tf[2]; int nt = wall_tri(k, tri, th, tf);
                for (int t = 0; t < nt; ++t) add_contact(wr, fr, th[t], 0.0, ckey(S_WALL + k, S_TAIL, tf[t]));
                cur_rank = rank_fish[ID_HEAD];
                Hit h = wall_circle(k, head, head_r);   if (h.hit) add_contact(wr, fr, h, 0.0, ckey(S_WALL + k, S_HEAD, 0));
                cur_rank = rank_fish[ID_MOUTH];
                h = wall_circle(k, mouth, mouth_r);     if (h.hit) add_contact(wr, fr, h, 0.0, ckey(S_WALL + k, S_MOUTH, 0));
            }
            for (int i = 0; i < N; ++i) {
                if (!alive[i]) continue;
                V2 c{PP[2*i], PP[2*i+1]};
                BRef pr_ = prey_ref(i);
                cur_rank = rank_prey[i]; cur_sub = 0;
                for (int k = 0; k < nw; ++k) {                   // prey <-> arena walls (e = 0)
                    Hit h = wall_circle(k, c, prey_r); if (h.hit) add_contact(wr, pr_, h, 0.0, ckey(S_WALL + k, S_PREY + (uint64_t)PID[i], 0));
                }
                for (int k = 0; k < ncw; ++k) {                  // prey <-> cloud walls (e = 0)
                    V2 a, b; double r; wall_seg(&CW[5 * k], a, b, r);
                    Hit h = seg_circle(a, b, r, c, prey_r); if (h.hit) add_contact(wr, pr_, h, 0.0, ckey(S_CLOUD + k, S_PREY + (uint64_t)PID[i], 0));
                }
                cur_sub = 1;
                cur_rank = std::max(rank_prey[i], rank_fish[ID_MOUTH]);
                if (PF[3*i]) { Hit h = circle_circle(mouth, mouth_r, c, prey_r); if (h.hit) add_contact(fr, pr_, h, 1.0, ckey(S_MOUTH, S_PREY + (uint64_t)PID[i], 0)); }
                cur_rank = std::max(rank_prey[i], rank_fish[ID_HEAD]);
                if (PF[3*i+1])  { Hit h = circle_circle(head, head_r, c, prey_r);   if (h.hit) add_contact(fr, pr_, h, 1.0, ckey(S_HEAD, S_PREY + (uint64_t)PID[i], 0)); }
                cur_rank = std::max(rank_prey[i], rank_fish[ID_TAIL]);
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
                    cur_rank = std::max(rank_prey[i], rank_prey[j]); cur_sub = 1;
                    if (h.hit) add_contact(prey_ref(i), prey_ref(j), h, 1.0, ckey(S_PREY + (uint64_t)std::min(PID[i], PID[j]), S_PREY + (uint64_t)std::max(PID[i], PID[j]), 0));
                }
            }
            if (pred_alive) {                                   // predator <-> fish (e = 1) unless ignored
                V2 pc_{D[0], D[1]};
                Hit hs[3] = {circle_circle(mouth, mouth_r, pc_, pred_r), circle_circle(head, head_r, pc_, pred_r),
                             tri_circle(tri, pc_, pred_r)};
                for (int k = 0; k < 3; ++k) if (hs[k].hit && !ign_pf[k]) {
                    cur_rank = std::max(rank_pred, rank_fish[k]); cur_sub = 1;
                    add_contact(fr, pred_ref(), hs[k], 1.0, ckey(S_PRED, (uint64_t)k + 1, 0));
                }
            }

            F[2] *= damp; F[3] *= damp; F[5] *= damp;          // integrate velocities (damping)
            for (int i = 0; i < N; ++i) if (alive[i]) { PV[2*i] *= damp; PV[2*i+1] *= damp; }
            if (pred_alive) { D[2] *= damp; D[3] *= damp; }

            std::stable_sort(contacts.begin(), contacts.end(), [](const Contact& a, const Contact& b) {
                return a.rank != b.rank ? a.rank < b.rank : a.sub < b.sub; });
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
            // shapes removed during the substep leave the tree after it (pymunk post-step removal)
            for (int i : captured_now) tree.remove(SID[i]);
            captured_now.clear();
            if (!pred_alive && pred_alive_in && tree.has(pred_shape_id)) tree.remove(pred_shape_id);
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
        .def("debug_wall_tail", &Physics::debug_wall_tail)
        .def("reset", &Physics::reset);
}
