"""Consolidate the §5.3 numbers into comparison.json."""
import json, os
OUT = r"D:/projPaperNew/results/shell_query_53"
def load(n):
    p = os.path.join(OUT, n)
    return json.load(open(p)) if os.path.exists(p) else None
def main():
    b = load("benchmark.json"); st = load("stage.json"); rs = load("render_summary.json")
    sp = load("step.json"); pr = load("precision.json"); bw = load("backward.json")
    ch = load("backward_chunk.json"); va = load("validation.json")
    rep = {"benchmark": {}, "stage": st, "render": rs and rs["summary"],
           "step": sp and sp["rows"], "precision": pr, "backward": bw,
           "chunk": ch}
    if b:
        for n, row in b["sets"]["obj"].items():
            rep["benchmark"][n] = {k: (v["median"] if isinstance(v, dict) else v)
                                   for k, v in row.items()}
    json.dump(rep, open(os.path.join(OUT, "comparison.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k in ("render", "step")}, indent=1))
    print("DONE")
if __name__ == "__main__":
    main()
