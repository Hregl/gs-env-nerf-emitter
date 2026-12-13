"""§4.75 reading 2: gradient agreement with the high-spp reference."""
import json, os
import numpy as np

OUT = r"D:/projPaperNew/results/head_sampling_75"


def main():
    ref = np.load(os.path.join(OUT, "grad_ref.npy"))
    rep = {"ref_l2": float(np.sqrt((ref ** 2).sum()))}
    for tag in ("A64", "B64"):
        g = np.load(os.path.join(OUT, f"grad_{tag}.npy"))
        num = float((g * ref).sum())
        den = float(np.sqrt((g ** 2).sum()) * np.sqrt((ref ** 2).sum()) + 1e-30)
        rel = float(np.sqrt(((g - ref) ** 2).sum()) / (np.sqrt((ref ** 2).sum()) + 1e-30))
        # top-5% magnitude overlap
        thr = np.percentile(np.abs(ref), 95)
        top_ref = np.abs(ref) >= thr
        thr_g = np.percentile(np.abs(g), 95)
        top_g = np.abs(g) >= thr_g
        iou = float((top_ref & top_g).sum() / max((top_ref | top_g).sum(), 1))
        rep[tag] = {"cosine": num / den, "rel_l2": rel, "top5_iou": iou,
                    "l2": float(np.sqrt((g ** 2).sum()))}
        print(tag, rep[tag])
    json.dump(rep, open(os.path.join(OUT, "grad_compare_75.json"), "w"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
