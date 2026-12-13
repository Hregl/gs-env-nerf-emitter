"""§4.14: score C/D novel EXRs and compare background costs across A/B/C/D."""
import os, json, cv2, numpy as np
REPO=r'D:/projPaperNew/third_party/nerf-emitter-main'
DATA=REPO+'/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated'
ARMS={'A':REPO+'/results/synthetic/teapot-unirough-0.2_bedroom_v2_brightcal_s16est_s43_u320/sdf-nerfacto/v1/novel256',
      'B':'D:/projPaperNew/results/teapot_bc110/novel256',
      'C':'D:/projPaperNew/results/teapot_scalecouple/C',
      'D':'D:/projPaperNew/results/teapot_scalecouple/D'}
OUT=r'D:/projPaperNew/results/teapot_scalecouple'
def exr(p):
    im=cv2.imread(p,cv2.IMREAD_UNCHANGED); return im[...,:3][...,::-1].astype(np.float32)
def lum(x): return x[...,0]*.2126+x[...,1]*.7152+x[...,2]*.0722
def main():
    frames=sorted(os.path.splitext(f)[0] for f in os.listdir(ARMS['A']) if f.endswith('.exr'))
    rep={'frames':frames,'arms':{}}
    for arm,base in ARMS.items():
        per=[]; lamp_err=[]; rest_err=[]; lamp_rel=[]; rest_rel=[]
        for f in frames:
            pred=exr(os.path.join(base,f+'.exr')); gt=exr(os.path.join(DATA,'images',f+'.exr'))
            m=cv2.imread(os.path.join(DATA,'masks',f+'.png'),cv2.IMREAD_UNCHANGED)[...,0]>128
            yp, yg = lum(pred), lum(gt); bg=~m; lamp=bg&(yg>20.0); rest=bg&(yg<=20.0)
            lamp_err.append(float(np.abs(yp[lamp]-yg[lamp]).mean()) if lamp.any() else None)
            rest_err.append(float(np.abs(yp[rest]-yg[rest]).mean()))
            lamp_rel.append(float(yp[lamp].sum()/max(yg[lamp].sum(),1e-9)) if lamp.any() else None)
            rest_rel.append(float(yp[rest].sum()/max(yg[rest].sum(),1e-9)))
        rep['arms'][arm]={'lamp_mae':float(np.mean([x for x in lamp_err if x is not None])),
                          'rest_mae':float(np.mean(rest_err)),
                          'lamp_ratio':float(np.mean([x for x in lamp_rel if x is not None])),
                          'rest_ratio':float(np.mean(rest_rel))}
        print(arm, rep['arms'][arm], flush=True)
    # official PSNR per arm if json exists
    for arm in ARMS:
        p=os.path.join(ARMS[arm],'official.json')
        if os.path.exists(p):
            d=json.load(open(p)); rep['arms'][arm]['psnr']=d['mean']['psnr']
            rep['arms'][arm]['ssim']=d['mean']['ssim']; rep['arms'][arm]['lpips']=d['mean']['lpips']
            rep['arms'][arm]['per_frame']={r['file']:r['psnr'] for r in d['per_frame']}
    json.dump(rep,open(os.path.join(OUT,'summary.json'),'w'),indent=2)
    print(json.dumps(rep['arms'],indent=1)[:2000])
if __name__=='__main__': main()
