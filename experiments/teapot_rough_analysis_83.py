"""§4.83 analysis: roughness 0.3097 (A) vs 0.2 (B)."""
import json, os
import numpy as np

OUT = r"D:/projPaperNew/results/teapot_rough_83"


def main():
    d = json.load(open(os.path.join(OUT, "rough83.json")))
    A = d["cells"]["A"]["cams"]; B = d["cells"]["B"]["cams"]
    cams = sorted(A)
    rep = {"per_camera": {}, "seeds": {}}
    for ci in cams:
        row = {}
        for k in ("psnr", "mae", "bright_mae", "rest_mae"):
            a = np.array(A[ci][k]); b = np.array(B[ci][k])
            row[k] = {"A": a.tolist(), "B": b.tolist(), "delta": (b - a).tolist(),
                      "mean_delta": float(np.mean(b - a))}
        rep["per_camera"][ci] = row
        print(ci, "dPSNR", [round(x, 3) for x in row["psnr"]["delta"]],
              "dMAE", [round(x, 5) for x in row["mae"]["delta"]],
              "dBright", [round(x, 5) for x in row["bright_mae"]["delta"]],
              "dRest", [round(x, 5) for x in row["rest_mae"]["delta"]])
    for si, s in enumerate(("1", "2")):
        dp = [rep["per_camera"][c]["psnr"]["delta"][si] for c in cams]
        db = [rep["per_camera"][c]["bright_mae"]["delta"][si] for c in cams]
        rep["seeds"][s] = {"dpsnr_mean": float(np.mean(dp)),
                           "dpsnr_wins": int(sum(1 for x in dp if x > 0)),
                           "dbright_mean": float(np.mean(db)),
                           "dbright_wins": int(sum(1 for x in db if x < 0))}
        print("seed", s, rep["seeds"][s])
    both_psnr = all(rep["seeds"][s]["dpsnr_wins"] >= 3 and rep["seeds"][s]["dpsnr_mean"] > 0
                    for s in rep["seeds"])
    both_bright = all(rep["seeds"][s]["dbright_wins"] >= 3 for s in rep["seeds"])
    rep["reading"] = {"bright_improves": bool(both_bright),
                      "foreground_improves": bool(both_psnr)}
    if both_bright and both_psnr:
        rep["reading"]["branch"] = "study_shared_roughness"
    elif both_bright:
        rep["reading"]["branch"] = "specular_diagnostic_only"
    else:
        rep["reading"]["branch"] = "end_intervention"
    print("reading", json.dumps(rep["reading"]))
    json.dump(rep, open(os.path.join(OUT, "analysis83.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
