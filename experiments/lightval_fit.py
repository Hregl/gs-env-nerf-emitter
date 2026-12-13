"""§4.16 step 2: fit a GS shell from the synthetic-room training backgrounds."""
import os, json, math
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2, torch
OUT = r"D:/projPaperNew/results/lightval"
N = 4608
R = 1.5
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
    import mitsuba as mi; mi.set_variant("cuda_ad_rgb")
    import sys; sys.path.insert(0, r"D:/projPaperNew/third_party/nerf-emitter-main/differentiable-sdf-rendering/python")
    from gs_env import GaussianEnv, QueryConfig
    from gs_env.angular import AngularIndex
    from gs_env.gaussians import quat_to_matrix
    from gs_env.support import SupportSurface
    cams=json.load(open(os.path.join(OUT,"cameras.json")))["centers"]
    target=np.array([0.0,0.0,1.2])
    dirs=fib(N)
    base_scale=R*math.tan(math.sqrt(4*math.pi/N)/2)*1.1
    geom={"centers":torch.tensor(dirs*R,dtype=torch.float32),
          "scales":torch.full((N,3),base_scale,dtype=torch.float32),
          "quats":torch.tensor([0.,0.,0.,1.]).repeat(N,1),
          "opacities":torch.full((N,),0.95),
          "sh":torch.zeros(N,1,3)}
    gs=GaussianEnv(*(geom[k].double().to("cuda") for k in ("centers","scales","quats","opacities","sh")))
    ix=AngularIndex(gs,(0.,0.,0.),1.5,0.7,support="sigma3")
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
        C=np.array(cams[j])-CENTER; f=np.array([0.0,0.0,0.0])-C; f/=np.linalg.norm(f)
        up=np.array([0,0,1.0]); r=np.cross(f,up); r/=max(np.linalg.norm(r),1e-9); u=np.cross(f,r)
        yy,xx=np.mgrid[0:512:STRIDE,0:512:STRIDE]
        yy=yy.ravel(); xx=xx.ravel()
        # perspective fov 55, 512 -> focal = 256/tan(27.5deg)
        fx=256.0/math.tan(math.radians(55/2))
        x=(xx+0.5-256.0)/fx; y=(yy+0.5-256.0)/fx
        d=(x[:,None]*r[None,:]+y[:,None]*u[None,:]-f[None,:])
        d/=np.linalg.norm(d,axis=1,keepdims=True)
        o=np.repeat(C[None,:],len(d),0)
        yv=torch.from_numpy(img[yy,xx].astype(np.float64)).cuda()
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
           "meta":{"source":"lightval synthetic room; GS shell fit from 180 training backgrounds",
                   "n_views":N_VIEWS,"n_rays":int(n_rays),"stride":STRIDE,"radius":R,"scale":base_scale}}
    torch.save(light,os.path.join(OUT,"gs_light.pt"))
    print("fit done; emission mean",float(x.mean()),"max",float(x.max()),flush=True)
    json.dump({"n_rays":int(n_rays),"emission_mean":float(x.mean()),"emission_max":float(x.max()),
               "ridge":ridge,"L":L},open(os.path.join(OUT,"fit.json"),"w"),indent=2)
if __name__=="__main__": main()
