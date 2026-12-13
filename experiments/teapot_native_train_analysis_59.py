"""§4.59 analysis: native training-pixel SSE, original vs near-direction light."""
import json, os
import numpy as np

OUT = r"D:/projPaperNew/results/teapot_native_train_59"


def main():
    o = json.load(open(os.path.join(OUT, "original.json")))
    n = json.load(open(os.path.join(OUT, "neardir.json")))
    rows = {}
    for s in o["per_view"]:
        a = o["per_view"][s]["sse"]; b = n["per_view"][s]["sse"]
        rows[s] = {"n": o["per_view"][s]["n_px"], "orig": a, "neardir": b,
                   "delta": b - a, "rel_pct": 100 * (b - a) / a if a else None}
    po, pn = o["pooled"]["sse"], n["pooled"]["sse"]
    out = {"per_view": rows,
           "pooled": {"orig_sse": po, "neardir_sse": pn, "delta": pn - po,
                      "rel_pct": 100 * (pn - po) / po if po else None,
                      "n_px": o["pooled"]["n_px"]},
           "wins": int(sum(1 for r in rows.values() if r["delta"] < 0)),
           "n_views": len(rows)}
    print("per-view:")
    for s, r in rows.items():
        print(" ", s, "n", r["n"], "orig %.3f neardir %.3f delta %+.3f (%+.2f%%)" % (
            r["orig"], r["neardir"], r["delta"], r["rel_pct"]))
    print("pooled", json.dumps(out["pooled"]))
    print("views where the near direction lowers the native SSE:", out["wins"], "/", out["n_views"])
    out["reading"] = ("neardir improves native training SSE" if pn < po else
                      "neardir worsens native training SSE")
    print(out["reading"])
    json.dump(out, open(os.path.join(OUT, "analysis.json"), "w"), indent=2)
    print("wrote analysis")


if __name__ == "__main__":
    main()
