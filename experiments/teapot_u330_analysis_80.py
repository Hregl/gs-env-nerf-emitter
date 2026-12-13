"""§4.80 analysis: u330 vs u320 on the 16 internal Teapot frames.

Groups by the observed background maximum (lamp visible if > 50 in linear
luminance; the frames split cleanly into ~93 and ~1-4).
"""
import argparse, json, os
import cv2, numpy as np

OUT = r"D:/projPaperNew/results/teapot_curve_76"
ROOT = r"D:/projPaperNew/third_party/nerf-emitter-main/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
LAMP_THR = 50.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="u330pin")
    args = ap.parse_args()
    A = json.load(open(os.path.join(OUT, "u320.json")))
    B = json.load(open(os.path.join(OUT, f"{args.tag}.json")))
    frames = sorted(set(A["frames"]) & set(B["frames"]))
    lamp, nol = [], []
    rows = {}
    for st in frames:
        exr = cv2.imread(os.path.join(ROOT, "images", st + ".exr"), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1].astype(np.float64)
        m = cv2.imread(os.path.join(ROOT, "masks", st + ".png"), cv2.IMREAD_GRAYSCALE) > 127
        bgmax = float((exr @ np.array([0.2126, 0.7152, 0.0722]))[~m].max())
        (lamp if bgmax > LAMP_THR else nol).append(st)
        dp = B["frames"][st]["official_psnr"] - A["frames"][st]["official_psnr"]
        dm = B["frames"][st]["mae"] - A["frames"][st]["mae"]
        rows[st] = {"group": A["frames"][st]["group"], "bg_max": bgmax,
                    "d_psnr": dp, "d_mae": dm,
                    "u320": A["frames"][st]["official_psnr"], "u330": B["frames"][st]["official_psnr"]}
        print("%s g%-3s bgmax %6.2f  u320 %.4f -> u330 %.4f  d %+.4f  dMAE %+.5f" % (
            st, A["frames"][st]["group"], bgmax, A["frames"][st]["official_psnr"],
            B["frames"][st]["official_psnr"], dp, dm))
    d = [v["d_psnr"] for v in rows.values()]
    rep = {"lamp": lamp, "nolamp": nol, "rows": rows,
           "mean_all": float(np.mean(d)),
           "mean_lamp": float(np.mean([rows[s]["d_psnr"] for s in lamp])),
           "mean_nolamp": float(np.mean([rows[s]["d_psnr"] for s in nol])),
           "wins": int(sum(1 for x in d if x > 0)), "n": len(d),
           "d_mae_all": float(np.mean([v["d_mae"] for v in rows.values()])),
           "abs_u320": A["aggregate"], "abs_u330": B["aggregate"]}
    rep["pass"] = bool(rep["mean_all"] >= 0.10 and rep["mean_lamp"] >= 0 and rep["mean_nolamp"] >= 0)
    print("lamp", lamp)
    print("nolamp", nol)
    print(json.dumps({k: rep[k] for k in ("mean_all", "mean_lamp", "mean_nolamp", "wins", "n", "d_mae_all", "pass")}, indent=1))
    print("abs u320", A["aggregate"], "abs u330", B["aggregate"])
    json.dump(rep, open(os.path.join(OUT, f"analysis80_{args.tag}.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
