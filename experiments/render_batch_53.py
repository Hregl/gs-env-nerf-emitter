"""Run the §5.3.7 render matrix (one process per mode/frame, both seeds)."""
import itertools, json, os, subprocess, sys
OUT = r"D:/projPaperNew/results/shell_query_53/render"
PY = r"D:/anaconda/envs/nerfemitter/python.exe"
SCRIPT = r"D:/projPaperNew/experiments/render_53.py"
def main():
    stems = sys.argv[1].split(",")
    modes = sys.argv[2].split(",")
    seeds = sys.argv[3]
    os.makedirs(OUT, exist_ok=True)
    for mode, stem in itertools.product(modes, stems):
        tags = [f"{mode}_{stem}_{s}" for s in seeds.split(",")]
        if all(os.path.exists(os.path.join(OUT, t + ".json")) for t in tags):
            print("skip", mode, stem, flush=True); continue
        log = os.path.join(OUT, f"{mode}_{stem}.log")
        with open(log, "w") as fh:
            r = subprocess.run([PY, SCRIPT, "--mode", mode, "--stem", stem,
                                "--seeds", seeds], stdout=fh, stderr=subprocess.STDOUT)
        print("done", mode, stem, r.returncode, flush=True)
    print("BATCH_DONE", flush=True)
if __name__ == "__main__":
    main()
