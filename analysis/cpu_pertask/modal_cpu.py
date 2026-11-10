"""Per-task CBC fit on Modal CPU (2 and 8 cores), then the comparison with the GPU panel fit. modal run modal_cpu.py"""
import json
import modal

app = modal.App("choson-cpu-pertask")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3")
         .add_local_python_source("conjoint")
         .add_local_dir(".", "/work"))


def run(cores):
    import os, runpy, sys, time
    import torch
    torch.set_num_threads(cores)
    os.chdir("/work"); sys.path.insert(0, "/work")
    import pertask
    t = time.time()
    fit = pertask.fit(1000)
    total = time.time() - t
    sys.argv = ["compare.py", "1000"]
    cmp = runpy.run_path("/work/compare.py")["RESULT"]
    return dict(cores=cores, total_s=total, fit=fit, compare=cmp)


@app.function(image=image, cpu=2, memory=4096, timeout=3 * 3600)
def cpu2():
    return run(2)


@app.function(image=image, cpu=8, memory=8192, timeout=3 * 3600)
def cpu8():
    return run(8)


@app.local_entrypoint()
def main():
    calls = [cpu2.spawn(), cpu8.spawn()]
    out = [c.get() for c in calls]
    json.dump(out, open("out_modal_cpu.json", "w"), indent=1)
    for o in out:
        print(o["cores"], "cores: total", round(o["total_s"]), "s;", {k: o["fit"][k] for k in ("eval_s", "fit_s", "se_s", "n_iter", "n_eval")})
        print(json.dumps({k: v for k, v in o["compare"].items() if k != "theta"}, indent=1))
