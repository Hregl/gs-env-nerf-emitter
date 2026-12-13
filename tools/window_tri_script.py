import numpy as np, torch, cv2, yaml, mitsuba as mi
mi.set_variant("cuda_ad_rgb")
from nerfstudio.utils.eval_utils import eval_setup
cfg=yaml.load(open("outputs/synthetic/teapot-unirough-0.2_bedroom_v2/sdf-nerfacto/v1/config.yml",encoding="utf-8"),Loader=yaml.Loader)
cfg.vis="none"; cfg.pipeline.gs_env_checkpoint=None
_,pipeline,_,_=eval_setup(None,_config=cfg,test_mode="test")
dm=pipeline.datamanager; cams=dm.mi_train_dataset.cameras
DATA="data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
VAL={10,60,110,160}
obs=[]
for j in range(len(cams)):
    idx=int(dm.cached_train[j]["image_idx"])
    im=cv2.imread(f"{DATA}/images/{idx:04d}.exr",cv2.IMREAD_UNCHANGED)
    if im is None: continue
    im=im[:,:,::-1].astype(np.float64)
    m=cv2.imread(f"{DATA}/masks/{idx:04d}.png",cv2.IMREAD_UNCHANGED)[...,0]>128
    lum=im.mean(-1); b=((lum>10)&(~m)).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(b,8)
    blobs=sorted([(int(st[i,4]),cen[i][0],cen[i][1]) for i in range(1,n) if st[i,4]>=20],reverse=True)[:2]
    if not blobs: continue
    rb=cams.generate_rays(torch.tensor([j]))
    o=np.asarray(rb.origins).reshape(512,512,3)[0,0].astype(np.float64)
    dirs=np.asarray(rb.directions).reshape(512,512,3).astype(np.float64)
    for area,u,v in blobs:
        uu=int(np.clip(u,0,511)); vv=int(np.clip(v,0,511))
        d=dirs[vv,uu]; d/=max(np.linalg.norm(d),1e-12)
        obs.append(dict(frame=idx,val=idx in VAL,o=o,d=d,area=area,u=u,v=v))
print("observations",len(obs),"fit",sum(1 for x in obs if not x["val"]),"val",sum(1 for x in obs if x["val"]))
fit=[x for x in obs if not x["val"]]
def closest(p1,d1,p2,d2):
    w0=p1-p2; a=d1@d1; b=d1@d2; c=d2@d2; dd=d1@w0; e=d2@w0; den=a*c-b*b
    if abs(den)<1e-12: return None
    s=(b*e-c*dd)/den; t=(a*e-b*dd)/den
    q1=p1+s*d1; q2=p2+t*d2
    return 0.5*(q1+q2),np.linalg.norm(q1-q2)
rng=np.random.default_rng(0)
def ransac(ol,eps=0.03,iters=4000):
    best=None
    for _ in range(iters):
        i,j=rng.choice(len(ol),2,replace=False)
        if ol[i]["frame"]==ol[j]["frame"]: continue
        r=closest(ol[i]["o"],ol[i]["d"],ol[j]["o"],ol[j]["d"])
        if r is None: continue
        P,dist=r
        if dist>0.1: continue
        inl=[k for k,x in enumerate(ol) if np.linalg.norm((x["o"]+max((P-x["o"])@x["d"],0)*x["d"])-P)<eps]
        if best is None or len(inl)>len(best[1]): best=(P,inl)
    return best
rem=fit[:]; wins=[]
for w in range(2):
    b=ransac(rem)
    if b is None or len(b[1])<4: break
    P,inl=b; wins.append((P,[rem[k]["frame"] for k in inl]))
    rem=[x for k,x in enumerate(rem) if k not in set(inl)]
for w,(P,fr) in enumerate(wins):
    print("window %d: P %s | %d inlier obs | %d frames e.g. %s"%(w,np.round(P,3),len(fr),len(set(fr)),sorted(set(fr))[:8]))
np.savez("D:/projPaperNew/results/window_positions.npz", **{f"P{w}":P for w,(P,_) in enumerate(wins)})
# validation: reproject into the VAL frames and compare with the detected blobs
vobs=[x for x in obs if x["val"]]
for w,(P,fr) in enumerate(wins):
    errs=[]
    for x in vobs:
        # project P into frame x: use the camera of that frame
        jj=[j for j in range(len(cams)) if int(dm.cached_train[j]["image_idx"])==x["frame"]]
        if not jj: continue
        rb=cams.generate_rays(torch.tensor([jj[0]]))
        o=np.asarray(rb.origins).reshape(512,512,3)[0,0].astype(np.float64)
        vv=P-o; vv/=np.linalg.norm(vv)
        dirs=np.asarray(rb.directions).reshape(512,512,3).astype(np.float64)
        cos=dirs@vv
        k=np.unravel_index(np.argmax(cos),cos.shape)
        du=k[1]-x["u"]; dv=k[0]-x["v"]
        errs.append(np.hypot(du,dv))
    if errs: print("window %d validation: median pixel err to nearest blob %.1f px (n=%d)"%(w,float(np.median(errs)),len(errs)))
