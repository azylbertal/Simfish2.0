# bench_env.py: time env steps; optionally save observations for comparison
import sys, time, io, contextlib, numpy as np
from utils.utils import read_config_file
from simulation import BaseEnvironment, Actions

cfg_file, actions_file = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 300
out = sys.argv[4] if len(sys.argv) > 4 else None

actions = Actions(); actions.from_hdf5(actions_file)
env = BaseEnvironment(env_variables=read_config_file(cfg_file), seed=1,
                      actions=actions.get_all_actions())
acts = np.random.default_rng(3).integers(0, env.num_actions, n)
obs = []
with contextlib.redirect_stdout(io.StringIO()):   # silence per-episode prints
    env.reset()
    t = time.perf_counter()
    for a in acts:
        ts = env.step(int(a))
        obs.append(ts.observation.observation[0].copy())
        if ts.last():
            env.reset()
    dt = time.perf_counter() - t
print(f"{n} steps: {1000*dt/n:.2f} ms/step  ({n/dt:.0f} steps/s)")
if out:
    np.save(out, np.array(obs))