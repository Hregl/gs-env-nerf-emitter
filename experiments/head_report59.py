"""Print §5.9 summary tables from summary59.json for the report."""
import json
import sys

s = json.load(open(sys.argv[1] if len(sys.argv) > 1 else
                   r"D:/projPaperNew/results/head_direction_59/summary59.json"))
TAGS = ["A256", "O256", "Z256", "L256", "D256", "S256", "J256", "N256"]
print("## absolute")
for h in ("gs", "nerf"):
    sc = s["scores"][h]
    for t in TAGS:
        m = sc["means"][t]
        print(f"{h} {t} psnr={m['psnr']:.4f} fg_psnr={m['fg_srgb_psnr']:.4f} "
              f"fg_mae={m['fg_srgb_mae']:.5f} ssim={m['ssim']:.4f} lpips={m['lpips']:.5f}")
print("## contrasts")
keys = ["Z-A", "L-A", "O-L", "O-Z", "O-A", "zero_marginal", "lit_marginal",
        "interaction", "zero_minus_lit", "D-A", "S-A", "J-A", "S-D", "J-S",
        "J-D", "J-O", "J-N", "A-N", "D-N", "S-N"]
for h in ("gs", "nerf"):
    sc = s["scores"][h]
    for k in keys:
        if k not in sc:
            continue
        v = sc[k]
        print(f"{h} {k} mean={v['mean']['psnr']:+.4f} ci=[{v['ci_db'][0]:+.4f},{v['ci_db'][1]:+.4f}] "
              f"seeds=[{v['seed_db'][0]:+.4f},{v['seed_db'][1]:+.4f}] "
              f"groups=[{','.join(f'{x:+.3f}' for x in v['group_db'])}] "
              f"wins={v['wins']} dmae={v['mean']['fg_srgb_mae']:+.5f} dlpips={v['mean']['lpips']:+.6f}")
print("## l20")
for h in ("gs", "nerf"):
    l = s["l20"][h]
    a = l["A256"]
    for t in TAGS:
        if not l.get(t):
            continue
        vals = {}
        for reg in ("core", "ring15", "ring5"):
            x = l[t][reg]["mean_mse"]; y = a[reg]["mean_mse"]
            vals[reg] = (x / y) if (x is not None and y) else None
        print(h, t, {k: (round(v, 4) if v is not None else None) for k, v in vals.items()})
    print(h, "0128 per frame", {t: {reg: round(l[t][reg]["per_frame"]["0128"]["mse"], 2)
                                   if "0128" in l[t][reg]["per_frame"] else None
                                   for reg in ("core", "ring15")} for t in TAGS if l.get(t)})
print("## timing/peak")
for h in ("gs", "nerf"):
    print(h, "timing", {t: {k: round(v, 4) for k, v in s["timing"][h][t].items() if "mean" in k or "sum" in k}
                        for t in TAGS})
    print(h, "ratios", {t: {k: round(v, 3) for k, v in r.items()}
                        for t, r in s["timing"][h]["ratios"].items()})
    print(h, "peak", s["peak"].get(h))
print("## decisions")
print(json.dumps(s["decisions"], indent=1)[:6000])
