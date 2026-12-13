"""§4.49: build the 180-frame g-scaled ellipse light from the training interval."""
import json, os, torch
C0 = 0.28209479177387814
BASE = r"D:/projPaperNew/results/head_build_180"
LIGHT = os.path.join(BASE, "ellipse_light", "head_ellipse_light.pt")
INTERVAL = os.path.join(BASE, "gain", "interval.json")
OUT = os.path.join(BASE, "gain", "head_ellipse_g.pt")
def main():
    info = json.load(open(INTERVAL)); g = info["g_selected_midpoint"]
    assert g is not None, "no common interval"
    ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
    sh = ck["sh"].double().clone(); e = torch.clamp(0.5 + C0 * sh, min=0.0)
    rad = ck["centers"].double().norm(dim=1); local = rad < 1.0
    e[local] *= float(g); sh2 = (e - 0.5) / C0
    ck2 = dict(ck); ck2["sh"] = sh2.float(); ck2["meta"] = dict(ck["meta"]); ck2["meta"]["near_gain"] = float(g)
    torch.save(ck2, OUT)
    print("g", g, "saved", OUT, "e mean", float(e.mean()), "max", float(e.max()))
if __name__ == "__main__":
    main()
