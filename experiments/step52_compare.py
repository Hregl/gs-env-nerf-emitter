"""Compare the one-step Q2 and fast training checkpoints."""
import json, os, re, sys
import torch
OUT = r"D:/projPaperNew/results/fast_query_52"
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
def ck(tag, step=2320):
    p = os.path.join(REPO, "outputs", "synthetic", f"head_step52_{tag}", "sdf-nerfacto", "v1",
                     "nerfstudio_models", f"step-{step:09d}.ckpt")
    return p if os.path.exists(p) else None
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="q2"); ap.add_argument("--b", default="fast")
    ap.add_argument("--out", default="step.json")
    args = ap.parse_args()
    a, b = ck(args.a), ck(args.b)
    rep = {args.a: a, args.b: b}
    if not a or not b:
        rep["error"] = "checkpoint missing"
        json.dump(rep, open(os.path.join(OUT, args.out), "w"), indent=1)
        print(json.dumps(rep, indent=1)); return
    A = torch.load(a, map_location="cpu", weights_only=False)["pipeline"]
    B = torch.load(b, map_location="cpu", weights_only=False)["pipeline"]
    rows = []
    for k in A:
        if k not in B:
            continue
        x, y = A[k], B[k]
        if not torch.is_tensor(x) or not torch.is_tensor(y) or x.shape != y.shape:
            continue
        if x.numel() == 0:
            continue
        d = (x.float() - y.float()).abs()
        rows.append({"key": k, "max": float(d.max()), "mean": float(d.mean()),
                     "n": int(x.numel()), "ref_abs_max": float(x.float().abs().max())})
    rows.sort(key=lambda r: -r["max"])
    rep["top"] = rows[:12]
    rep["n_tensors"] = len(rows)
    # aggregate
    rep["global_max"] = max(r["max"] for r in rows)
    json.dump(rep, open(os.path.join(OUT, args.out), "w"), indent=1)
    print(json.dumps(rep["top"], indent=1))
    print("global max", rep["global_max"]); print("DONE")
if __name__ == "__main__":
    main()
