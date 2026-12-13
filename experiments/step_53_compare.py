"""§5.3.8 compare one-step checkpoints: V3 / V3 repeat / shell."""
import json, os, sys
import torch
OUT = r"D:/projPaperNew/results/shell_query_53"
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
KEYS = {"sdf": "SamplingIntegrator.sdf.data",
        "reflectance": "diffuse-bsdf.reflectance.volume.data"}
def path(tag, step=2320):
    return os.path.join(REPO, "outputs", "synthetic", f"head_step53_{tag}", "sdf-nerfacto",
                        "v1", "nerfstudio_models", f"step-{step:09d}.ckpt")
def compare(pa, pb):
    A = torch.load(pa, map_location="cpu", weights_only=False)["pipeline"]
    B = torch.load(pb, map_location="cpu", weights_only=False)["pipeline"]
    out = {}
    for name, key in KEYS.items():
        x = A[key].float(); y = B[key].float()
        d = (x - y).flatten()
        if d.numel() > 2_000_000:            # quantile() has a size limit
            dq = d[:: max(1, d.numel() // 1_000_000)]
        else:
            dq = d
        denom = max(float(x.abs().sum()), 1e-30)
        out[name] = {"max": float(d.abs().max()), "mean": float(d.abs().mean()),
                     "p99": float(torch.quantile(dq.abs(), 0.99)),
                     "p999": float(torch.quantile(dq.abs(), 0.999)),
                     "rel_l1": float(d.abs().sum() / denom),
                     "rel_l2": float(torch.linalg.norm(d) / max(float(torch.linalg.norm(x)), 1e-30)),
                     "cosine": float(torch.dot(x.flatten(), y.flatten()) /
                                     max(float(torch.linalg.norm(x) * torch.linalg.norm(y)), 1e-30))}
    return out
def main():
    tags = sys.argv[1].split(",") if len(sys.argv) > 1 else ["v3", "v3b", "shell"]
    rep = {}
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            a, b = tags[i], tags[j]
            if not (os.path.exists(path(a)) and os.path.exists(path(b))):
                continue
            rep[f"{a}_vs_{b}"] = compare(path(a), path(b))
    json.dump(rep, open(os.path.join(OUT, "step_compare.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1)); print("DONE")
if __name__ == "__main__":
    main()
