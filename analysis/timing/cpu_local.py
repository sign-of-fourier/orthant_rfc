"""Same timing on this box's CPU (free): the medium line is 'a few minutes on CPU'."""
import json, sys
sys.path.insert(0, ".")
from timing_app import time_cfg
res = [time_cfg(dict(name=n, J=J, N=N, T=12, M=256, evals=1, hb=200), device="cpu", budget=300)
       for n, J, N in [("cpu_a", 12, 300), ("cpu_b", 12, 1000), ("cpu_c", 20, 1000)]]
json.dump(res, open("out_cpu.json", "w"), indent=1)
