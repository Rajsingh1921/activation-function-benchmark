import json, glob, math, sys, os
src = sys.argv[1]; out = sys.argv[2]
ACTS = ["sigmoid","tanh","relu","leaky_relu","elu","swish","gelu"]
DEPTHS = [3,5,10]
runs = {}
for f in glob.glob(os.path.join(src, "results/runs/*.json")):
    d = json.load(open(f))
    runs.setdefault(d["depth"], {}).setdefault(d["activation"], []).append(d)
def r(x, n=4): return None if x is None else round(x, n)
def sig(x, n=3): return float(f"{x:.{n}g}")
data = {"acts": ACTS, "depths": DEPTHS, "runs": {}}
cfg = None
for dep in DEPTHS:
    data["runs"][dep] = {}
    for a in ACTS:
        rs = sorted(runs[dep][a], key=lambda d: d["seed"])
        cfg = rs[0]["config"]
        E = len(rs[0]["history"]["val_acc"])
        va = [[d["history"]["val_acc"][e] for d in rs] for e in range(E)]
        tl = [[d["history"]["train_loss"][e] for d in rs] for e in range(E)]
        L = len(rs[0]["history"]["grad_norms"][0])
        grad = [[sig(math.exp(sum(math.log(d["history"]["grad_norms"][e][l]) for d in rs)/len(rs)))
                 for l in range(L)] for e in range(E)]
        data["runs"][dep][a] = {
            "seeds": [d["seed"] for d in rs],
            "val": [r(sum(v)/len(v)) for v in va],
            "valLo": [r(min(v)) for v in va],
            "valHi": [r(max(v)) for v in va],
            "loss": [r(sum(v)/len(v)) for v in tl],
            "grad": grad,
            "test": [r(d["test_acc"]) for d in rs],
            "ett": [d["epochs_to_target"] for d in rs],
            "stt": [d["steps_to_target"] for d in rs],
            "time": [round(d["train_time_s"],1) for d in rs],
            "params": rs[0]["n_params"],
            "spe": rs[0]["steps_per_epoch"],
        }
data["config"] = cfg
json.dump(data, open(out, "w"), separators=(",", ":"))
print(os.path.getsize(out), "bytes;", {d: len(runs[d]) for d in runs}, cfg)
