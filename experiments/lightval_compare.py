"""§4.16 step 3: compare the fitted GS light with GT incident maps at held-out positions."""
import os, json, math
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch
OUT=r"D:/projPaperNew/results/lightval"; CENTER=np.array([0.0,0.0,1.2])
POS={"pos0":CENTER,"posL":CENTER+np.array([-0.5,0,0]),"posR":CENTER+np.array([0.5,0,0])}
def exr(p):
    im=cv2.imread(p,cv2.IMREAD_UNCHANGED); return im[...,:3][...,::-1].astype(np.float32)
def lum(x): return x[...,0]*.2126+x[...,1]*.7152+x[...,2]*.0722
def main():
    import mitsuba as mi; mi.set_variant("cuda_ad_rgb")
    import sys; sys.path.insert(0,r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
    import sensors.spherical_sensor  # noqa
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.query import query_indexed
    ck=torch.load(os.path.join(OUT,"gs_light.pt"),map_location="cpu",weights_only=False)
    gs=GaussianEnv(*(ck[k].double().to("cuda") for k in ("centers","scales","quats","opacities","sh")))
    ix=AngularIndex(gs,(0.,0.,0.),1.5,0.7,support="sigma3")
    qcfg=QueryConfig(max_depth=2,support="sigma3",chunk_size=8192,fast_topk=True,
                     candidate_k=min(ix.k_bin,max(64,ix.k_req)))
    rep={}
    W,H=256,128
    for name,p in POS.items():
        gt=exr(os.path.join(OUT,"incident",name+".exr"))
        sph={"type":"spherical","to_world":mi.ScalarTransform4f.translate(p.tolist()),
             "film":{"type":"hdrfilm","width":W,"height":H,"pixel_format":"rgb","rfilter":{"type":"box"}},
             "sampler":{"type":"independent","sample_count":1}}
        sensor=mi.load_dict(sph)
        yy,xx=np.mgrid[0:H,0:W]
        pos=mi.Point2f(((xx.ravel()+0.5)/W).astype(np.float32),((yy.ravel()+0.5)/H).astype(np.float32))
        rays,_=sensor.sample_ray(0.,0.,pos,mi.Point2f(0.5,0.5))
        d=np.asarray(rays.d).reshape(-1,3).astype(np.float64)
        o=np.repeat((p-CENTER)[None,:],len(d),0)
        pred=query_indexed(gs,torch.tensor(o).double().cuda(),torch.tensor(d).double().cuda(),ix,cfg=qcfg).cpu().numpy()
        pred=pred.reshape(H,W,3); g=gt[:,:,:3]
        yp,yg=lum(pred),lum(g)
        th=np.pi*((yy+0.5)/H); w=np.sin(th).astype(np.float64)
        def diff_irr(n):
            n=np.asarray(n,float); n/=np.linalg.norm(n)
            cos=np.clip(d@n,0,None).reshape(H,W)
            Eg=float((yg*cos*w).sum()*4*np.pi/ (W*H)); Ep=float((yp*cos*w).sum()*4*np.pi/(W*H))
            return Ep/Eg if Eg else None
        dirs={"px":[1,0,0],"nx":[-1,0,0],"py":[0,1,0],"ny":[0,-1,0],"pz":[0,0,1],"nz":[0,0,-1]}
        irr={k:float(diff_irr(v)) for k,v in dirs.items()}
        # glossy proxy: mirror direction for normals and a fixed view
        gloss={}
        for nk,n in dirs.items():
            n=np.asarray(n,float); n/=np.linalg.norm(n)
            vv=np.array([0.5,0.3,0.81]); vv/=np.linalg.norm(vv)
            r=2*(n@vv)*n-vv; r/=np.linalg.norm(r)
            def cone(img):
                c=(d@r).reshape(H,W); m=c>math.cos(math.radians(10))
                if m.sum()==0: return None
                L=lum(img); return float((L[m]*w[m]).sum()/w[m].sum())
            gv,pv=cone(g),cone(pred); gloss[nk]=float(pv/gv) if gv else None
        rep[name]={"lamp_total_ratio":float(yp.sum()/max(yg.sum(),1e-9)),
                   "luminance_ratio":float(yp.mean()/max(yg.mean(),1e-9)),
                   "median_abs_rel_error":float(np.median(np.abs(yp-yg)/np.maximum(yg,0.02))),
                   "psnr_rel":float(10*np.log10(1/max(((yp-yg)**2).mean(),1e-12))),
                   "diffuse_irradiance_ratio":irr,
                   "glossy_ratio_1view":gloss}
        print(name,json.dumps(rep[name],indent=1),flush=True)
    json.dump(rep,open(os.path.join(OUT,"compare.json"),"w"),indent=2)
    print("wrote",OUT)
if __name__=="__main__": main()
