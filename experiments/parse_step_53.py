"""Assemble step.json from the [timing] lines and CUDA-event dumps."""
import glob, json, os, re, sys
OUT = r"D:/projPaperNew/results/shell_query_53"
def main():
    rows = {}
    for tag in ("v3", "v3b", "shell"):
        cands = [os.path.join(OUT, f"step_{tag}2.log"), os.path.join(OUT, f"step_{tag}.log")]
        p = next((c for c in cands
                  if os.path.exists(c) and "q_rays=" in open(c, encoding="utf-8", errors="ignore").read()), None)
        if p is None:
            continue
        if not os.path.exists(p):
            continue
        txt = open(p, encoding="utf-8", errors="ignore").read()
        m = re.findall(r"render=([\d.]+)s backward=([\d.]+)s total=([\d.]+)s peak=([\d.]+)GB", txt)
        if not m:
            continue
        r = [float(x) for x in m[-1]]
        ev = os.path.join(OUT, f"events_{tag}.json")
        fq = bq = None
        if os.path.exists(ev):
            e = json.load(open(ev))
            fq = e.get("fwd", {}).get("s_sum")
            bq = e.get("bwd", {}).get("s_sum")
        rows[tag] = {"render": r[0], "backward": r[1], "total": r[2], "peak_GB": r[3],
                     "fwd_q": fq, "bwd_q": bq,
                     "mi_step": (re.findall(r"mi_step[= ]+(\d+)", txt) or [None])[-1]}
    json.dump({"rows": rows}, open(os.path.join(OUT, "step.json"), "w"), indent=1)
    print(json.dumps(rows, indent=1)); print("DONE")
if __name__ == "__main__":
    main()
