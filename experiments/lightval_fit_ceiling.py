"""§4.29: fit arm Q (P geometry + extra ceiling views, equal ray budget)."""
import os, json, math
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch
OUT = r"D:/projPaperNew/results/lightval"
N = 4608
R = 2.2
CENTER = np.array([0.0, 0.0, 1.2], np.float64)
STRIDE = 8
N_VIEWS = 180
def fib(n):
    i = np.arange(n)+0.5
    phi = np.arccos(1-2*i/n); th = np.pi*(1+5**0.5)*i
    return np.stack([np.sin(phi)*np.cos(th), np.sin(phi)*np.sin(th), np.cos(phi)],1)
def exr(p):
    im=cv2.imread(p,cv2.IMREAD_UNCHANGED); return im[...,:3][...,::-1].astype(np.float32)
def main():
    import sys as _s
    arm="Q"
    import mitsuba as mi; mi.set_variant("cuda_ad_rgb")
    import sys; sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface
    sys.path.insert(0, r"D:/projPaperNew/experiments")
    from lightval_scene import scene_dict, look_at
    sys_path_msg = None
    cams=json.load(open(os.path.join(OUT,"cameras.json")))["centers"]
    target=np.array([0.0,0.0,1.2])
    dirs=fib(N)
    base_scale=R*math.tan(math.sqrt(4*math.pi/N)/2)*1.1
    centers_np = dirs*R
    scales_np = np.full((N,3), base_scale)
    if arm in ("B", "P", "Q"):
        lamp_x, hy, hz, cz = -1.98, 0.5, 0.5, 0.1  # local frame (CENTER at z=1.2)
        hit = centers_np[:,0] < -1e-6
        t = np.zeros(N)
        t[hit] = (lamp_x - 0.0) / centers_np[hit,0]
        P = centers_np*t[:,None]
        onface = hit & (np.abs(P[:,1]-0.0) <= hy) & (np.abs(P[:,2]-cz) <= hz)
        if arm == "B":
            centers_np[onface] = P[onface]
            scales_np[onface] = scales_np[onface]*(t[onface,None]/R)
            print("arm B: moved", int(onface.sum()), "Gaussians to the lamp face", flush=True)
        elif arm in ("P", "Q"):
            idx = np.nonzero(onface)[0]
            cells = []
            for b in range(9):
                n = 10 if b < 6 else 9
                for c in range(n):
                    cells.append((b, c, n))
            assert len(cells) == len(idx) == 87, (len(cells), len(idx))
            thick = base_scale
            for row, (b, c, n) in zip(idx, cells):
                sy = 1.0 / n; sz = 1.0 / 9
                centers_np[row] = [lamp_x + 0.005, -0.5 + (c + 0.5) * sy,
                                   -0.4 + (b + 0.5) * sz]
                scales_np[row] = [thick, sy / 2, sz / 2]
            print("arm P: paved", len(idx), "Gaussians on 87 near-equal cells", flush=True)
    geom={"centers":torch.tensor(centers_np,dtype=torch.float32),
          "scales":torch.tensor(scales_np,dtype=torch.float32),
          "quats":torch.tensor([0.,0.,0.,1.]).repeat(N,1),
          "opacities":torch.full((N,),0.95),
          "sh":torch.zeros(N,1,3)}
    gs=GaussianEnv(*(geom[k].double().to("cuda") for k in ("centers","scales","quats","opacities","sh")))
    ix=AngularIndex(gs,(0.,0.,0.),2.2,0.7,support="sigma3")
    qcfg=QueryConfig(max_depth=2,support="sigma3",chunk_size=8192,fast_topk=True,
                     candidate_k=min(ix.k_bin,max(64,ix.k_req)))
    centers=gs.centers.double(); scales=gs.scales.double(); quats=gs.quats.double(); opac=gs.opacities.double()
    rotm=quat_to_matrix(quats)
    def weights_for(o,d):
        idx,mask,count,fallback=ix.select(o,d,qcfg.candidate_k)
        good = ~fallback
        m,k=idx.shape
        cg=centers[idx]; sg=scales[idx]; rg=rotm[idx]; og=opac[idx]
        o_l=torch.einsum("mkj,mkji->mki",o[:,None,:]-cg,rg)/sg
        d_l=torch.einsum("mj,mkji->mki",d,rg)/sg
        sup=SupportSurface("sigma3",dtype=o.dtype)
        t_hit,valid=sup.hit(o_l,d_l); valid=valid&mask
        t_hit=torch.where(valid,t_hit,torch.full_like(t_hit,float("inf")))
        a=(d_l*d_l).sum(-1); b=(o_l*d_l).sum(-1)
        t=-b/torch.clamp(a,min=1e-30); p=o_l+t[...,None]*d_l
        dens=torch.exp(-0.5*(p*p).sum(-1))
        alpha=torch.clamp(og*dens,max=qcfg.alpha_clamp); alpha=torch.where(valid,alpha,torch.zeros_like(alpha))
        steps=max(1,min(qcfg.max_depth,k)); order=torch.topk(t_hit,steps,1,largest=False,sorted=True).indices
        nv=valid.sum(1); beta=torch.ones(m,dtype=o.dtype,device=o.device); alive=nv>0
        js=[];ws=[]
        for kk in range(steps):
            ok=order[:,kk]; sa=alive&(kk<nv); ak=alpha.gather(1,ok[:,None]).squeeze(1)
            w=beta*ak; w=torch.where(sa,w,torch.zeros_like(w)); gj=idx.gather(1,ok[:,None]).squeeze(1)
            w = torch.where(good, w, torch.zeros_like(w))
            js.append(torch.where(sa,gj,torch.full_like(gj,-1))); ws.append(w)
            beta=torch.where(sa,beta*(1-ak),beta); alive=sa&(beta>qcfg.transmittance_cutoff)
        return js,ws
    A=torch.zeros(N*N,dtype=torch.float64,device="cuda"); bb=torch.zeros(N,3,dtype=torch.float64,device="cuda")
    n_rays=0
    for j in range(N_VIEWS):
        img=exr(os.path.join(OUT,"images",f"{j:04d}.exr"))
        C=np.array(cams[j])
        sc_sensor=mi.load_dict(scene_dict(look_at(C,CENTER)))
        sensor=sc_sensor.sensors()[0]
        yy,xx=np.mgrid[0:512:STRIDE,0:512:STRIDE]
        yy=yy.ravel(); xx=xx.ravel()
        pos=mi.Point2f(((xx+0.5)/512.0).astype(np.float32),((yy+0.5)/512.0).astype(np.float32))
        rays,_=sensor.sample_ray(0.,0.,pos,mi.Point2f(0.5,0.5))
        o=np.asarray(rays.o).reshape(-1,3).astype(np.float64)-CENTER
        d=np.asarray(rays.d).reshape(-1,3).astype(np.float64)
        yv=torch.from_numpy(img[yy,xx].astype(np.float64)).cuda()
        if arm == "Q":
            keep = np.arange(len(o)) % 30 != 0
            o, d, yv = o[keep], d[keep], yv[torch.from_numpy(keep).cuda()]
        o_t=torch.from_numpy(o).double().cuda(); d_t=torch.from_numpy(d).double().cuda()
        for st in range(0,len(o_t),16384):
            en=min(st+16384,len(o_t))
            js,ws=weights_for(o_t[st:en],d_t[st:en])
            for jj,ww in zip(js,ws):
                v=jj>=0; g=torch.where(v,jj,torch.zeros_like(jj))
                A.index_add_(0,g*N+g,ww*ww); bb.index_add_(0,g,ww[:,None]*yv[st:en])
            if len(js)>=2:
                j1,w1=js[0],ws[0]; j2,w2=js[1],ws[1]; v=(j1>=0)&(j2>=0)
                g1=torch.where(v,j1,torch.zeros_like(j1)); g2=torch.where(v,j2,torch.zeros_like(j2))
                cr=w1*w2*v; A.index_add_(0,g1*N+g2,cr); A.index_add_(0,g2*N+g1,cr)
        n_rays+=len(o_t)
        if j%20==0: print("view",j,"rays",n_rays,flush=True)
    if arm == "Q":
        info = json.load(open(os.path.join(OUT, "extra_views.json")))
        tgt = np.array(info["target"])
        for k, pose in enumerate(info["poses"]):
            img = exr(os.path.join(OUT, "images_extra", f"{k:04d}.exr"))
            sc_sensor = mi.load_dict(scene_dict(look_at(np.array(pose), tgt)))
            sensor = sc_sensor.sensors()[0]
            yy, xx = np.mgrid[0:512:STRIDE, 0:512:STRIDE]
            yy = yy.ravel(); xx = xx.ravel()
            pos = mi.Point2f(((xx + .5) / 512).astype(np.float32), ((yy + .5) / 512).astype(np.float32))
            rays, _ = sensor.sample_ray(0., 0., pos, mi.Point2f(0.5, 0.5))
            o = np.asarray(rays.o).reshape(-1, 3).astype(np.float64) - CENTER
            d = np.asarray(rays.d).reshape(-1, 3).astype(np.float64)
            yv = torch.from_numpy(img[yy, xx].astype(np.float64)).cuda()
            o_t = torch.from_numpy(o).double().cuda(); d_t = torch.from_numpy(d).double().cuda()
            for st in range(0, len(o_t), 16384):
                en = min(st + 16384, len(o_t))
                js, ws = weights_for(o_t[st:en], d_t[st:en])
                for jj, ww in zip(js, ws):
                    v = jj >= 0; g = torch.where(v, jj, torch.zeros_like(jj))
                    A.index_add_(0, g * N + g, ww * ww); bb.index_add_(0, g, ww[:, None] * yv[st:en])
                if len(js) >= 2:
                    j1, w1 = js[0], ws[0]; j2, w2 = js[1], ws[1]; v = (j1 >= 0) & (j2 >= 0)
                    g1 = torch.where(v, j1, torch.zeros_like(j1)); g2 = torch.where(v, j2, torch.zeros_like(j2))
                    cr = w1 * w2 * v
                    A.index_add_(0, g1 * N + g2, cr); A.index_add_(0, g2 * N + g1, cr)
            n_rays += len(o_t)
            print("extra view", k, "rays", n_rays, flush=True)
    diag=torch.diagonal(A.reshape(N,N)).clone(); ridge=1e-8*float(diag.mean())
    Am=A.reshape(N,N)+torch.eye(N,dtype=torch.float64,device="cuda")*ridge; Am=0.5*(Am+Am.T)
    v=torch.randn(N,dtype=torch.float64,device="cuda"); v/=v.norm()
    for _ in range(50): v=Am@v; L=float(v.norm()); v/=v.norm()
    x=torch.zeros(N,3,dtype=torch.float64,device="cuda"); yv2=x.clone(); t=1.0
    for it in range(2000):
        gr=Am@yv2-bb; xn=torch.clamp(yv2-gr/L,min=0.0)
        tn=0.5*(1+(1+4*t*t)**0.5); yv2=xn+((t-1)/tn)*(xn-x); x=xn; t=tn
    sh=((x-0.5)/0.28209479177387814).float().unsqueeze(1)
    light={"centers":geom["centers"],"scales":geom["scales"],"quats":geom["quats"],
           "opacities":geom["opacities"],"sh":sh,
           "meta":{"source":"lightval synthetic room; P geometry; 180 views (every 30th ray dropped) + 6 extra ceiling views",
                   "n_views":N_VIEWS,"n_rays":int(n_rays),"stride":STRIDE,"radius":R,"scale":base_scale}}
    torch.save(light,os.path.join(OUT,f"gs_light_{arm}.pt"))
    print("fit done; emission mean",float(x.mean()),"max",float(x.max()),flush=True)
    json.dump({"n_rays":int(n_rays),"emission_mean":float(x.mean()),"emission_max":float(x.max()),
               "ridge":ridge,"L":L},open(os.path.join(OUT,f"fit_{arm}.json"),"w"),indent=2)
if __name__=="__main__": main()
