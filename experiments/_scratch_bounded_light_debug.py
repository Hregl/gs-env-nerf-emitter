import os, json, numpy as np, torch, yaml
from pathlib import Path
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1"); os.environ.setdefault("PYTHONUTF8", "1")
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
from nerfstudio.utils.eval_utils import eval_setup
from gs_env import GaussianEnv, QueryConfig
from gs_env.angular import AngularIndex
from gs_env.gaussians import quat_to_matrix
from gs_env.support import SupportSurface
import cv2
REPO = r"D:/projPaperNew/third_party/nerf-emitter-main"
DATA = REPO + "/data/instant-ngp/teapot-unirough-0.2_in_bedroom_v2_rotated"
CFG = REPO + "/outputs/synthetic/teapot-unirough-0.2_bedroom_v2_mappair_init/sdf-nerfacto/v1/config.yml"
LIGHT = r"D:/projPaperNew/results/teapot_bounded_light_54/teapot_light_bounded.pt"
ck = torch.load(LIGHT, map_location="cpu", weights_only=False)
meta = ck["meta"]; n_shell = int(meta["n_shell"])
planes = meta["lamp_planes"]; lid = np.array(meta["local_lamp_ids"])
cfg = yaml.load(open(CFG, encoding="utf-8"), Loader=yaml.Loader)
cfg.vis="none"; cfg.load_dir=Path(os.path.dirname(CFG))/"nerfstudio_models"; cfg.load_step=1999
cfg.pipeline.gs_env_checkpoint=None; cfg.pipeline.env_map_path=None
_, pipeline, _, _ = eval_setup(None, _config=cfg, test_mode="test")
scene = pipeline.sdf_scene; env = scene.environment(); s=float(pipeline.scene_scale); dm=pipeline.datamanager; rot=pipeline.rotater
files=[os.path.basename(str(x)) for x in dm.mi_train_dataparser_outputs.image_filenames]
gs = GaussianEnv(*(ck[k].double().cuda() for k in ("centers","scales","quats","opacities","sh")))
ix = AngularIndex(gs,(0.,0.,0.),1.5,0.6,support="sigma3")
qcfg = QueryConfig(max_depth=2, support="sigma3", chunk_size=8192, fast_topk=True, candidate_k=min(ix.k_bin,max(64,ix.k_req)))
print("N",gs.centers.shape[0],"n_shell",n_shell,"k",qcfg.candidate_k)
centers=gs.centers.double(); scales=gs.scales.double(); quats=gs.quats.double(); opac=gs.opacities.double(); rotm=quat_to_matrix(quats)
plP=torch.tensor([p["P"] for p in planes],dtype=torch.float64,device="cuda")
pln=torch.tensor([p["n"] for p in planes],dtype=torch.float64,device="cuda")
ple1=torch.tensor([p["e1"] for p in planes],dtype=torch.float64,device="cuda")
ple2=torch.tensor([p["e2"] for p in planes],dtype=torch.float64,device="cuda")
plr=torch.tensor([p["r"] for p in planes],dtype=torch.float64,device="cuda")
# local centers / planes
lc = centers[n_shell:]; print("local centers radius", lc.norm(dim=1).min().item(), lc.norm(dim=1).max().item(), "scales", scales[n_shell:].mean(0))
for li,p in enumerate(planes[:3]):
    print("lamp",li,"P",np.round(p["P"],3),"r",round(p["r"],5),"n",np.round(p["n"],3))
# find a build view with lamps
j_found=None
for j in range(len(files)):
    im=cv2.imread(os.path.join(DATA,"images",files[j]),cv2.IMREAD_UNCHANGED)[...,:3][...,::-1].astype(np.float32)
    m=cv2.imread(os.path.join(DATA,"masks",files[j].replace(".exr",".png")),cv2.IMREAD_UNCHANGED)
    if m.ndim==3: m=m[...,0]
    lamp=(~(m>128))&(im.mean(-1)>20)
    if lamp.sum()>100:
        j_found=j; break
print("view",j_found,files[j_found],"lamp px",int(lamp.sum()))
sensor=dm.mi_train_sensor_generator(j_found); rot.apply_sdf_scene(scene,j_found); rot.apply_mi_sensor(sensor,j_found)
rows,cols=np.nonzero(lamp)
pos=mi.Point2f(((cols+0.5)/512.0).astype(np.float32),((rows+0.5)/512.0).astype(np.float32))
rays,_=sensor.sample_ray(0.0,0.0,pos,mi.Point2f(0.5,0.5))
o=np.asarray(rays.o).reshape(-1,3).astype(np.float32); d=np.asarray(rays.d).reshape(-1,3).astype(np.float32)
inv=env.world_transform().inverse()
p=inv.transform_affine(mi.Point3f(*[o[:,c] for c in range(3)])); dv=inv.transform_affine(mi.Vector3f(*[d[:,c] for c in range(3)]))
p_gl=torch.stack([torch.from_numpy(np.asarray(p.z)).double(),torch.from_numpy(np.asarray(p.x)).double(),torch.from_numpy(np.asarray(p.y)).double()],1).cuda()
p_gl=(p_gl*2-1)*s
d_gl=torch.stack([torch.from_numpy(np.asarray(dv.z)).double(),torch.from_numpy(np.asarray(dv.x)).double(),torch.from_numpy(np.asarray(dv.y)).double()],1).cuda()
d_gl=d_gl/d_gl.norm(dim=1,keepdim=True)
idx,mask,count,fb=ix.select(p_gl,d_gl,qcfg.candidate_k)
print("select",idx.shape,"fallback",int(fb.sum()),"local selected per ray mean",float((idx>=n_shell).float().sum(1).mean()),"max",int((idx>=n_shell).sum(1).max()))
# weights/alpha for the selected
m_,k_=idx.shape
cg=centers[idx]; sg=scales[idx]; rg=rotm[idx]; og=opac[idx]
o_l=torch.einsum("mkj,mkji->mki",p_gl[:,None,:]-cg,rg)/sg
d_l=torch.einsum("mj,mkji->mki",d_gl,rg)/sg
sup=SupportSurface("sigma3",dtype=p_gl.dtype); th,valid=sup.hit(o_l,d_l); valid=valid&mask
th=torch.where(valid,th,torch.full_like(th,float("inf")))
a=(d_l*d_l).sum(-1); b=(o_l*d_l).sum(-1); tp=-b/torch.clamp(a,min=1e-30)
pl=o_l+tp[...,None]*d_l; dens=torch.exp(-0.5*(pl*pl).sum(-1))
al=torch.clamp(og*dens,max=qcfg.alpha_clamp); al=torch.where(valid,al,torch.zeros_like(al))
loc=(idx>=n_shell)
print("local count",int(loc.sum()))
print("local mask mean",float(mask[loc].float().mean()),"valid mean",float(valid[loc].float().mean()))
print("local dens mean/max",float(dens[loc].mean()),float(dens[loc].max()))
print("local th finite mean",float(torch.where(torch.isfinite(th[loc]),th[loc],torch.zeros_like(th[loc])).sum()/max(1,int(torch.isfinite(th[loc]).sum()))))
print("local alpha max/mean (local entries)",float(al[loc].max()) if loc.any() else None,float(al[loc].mean()) if loc.any() else None)
# boundary inside for the local entries
if loc.any():
    ri,ki=torch.nonzero(loc,as_tuple=True); li=lid[idx[ri,ki].cpu().numpy()-n_shell]
    li_t=torch.tensor(li,dtype=torch.long,device="cuda")
    P=plP[li_t]; nrm=pln[li_t]; e1=ple1[li_t]; e2=ple2[li_t]; rr=plr[li_t]
    nd=(d_gl[ri]*nrm).sum(-1); t=((P-p_gl[ri])*nrm).sum(-1)/torch.where(nd.abs()>1e-9,nd,torch.full_like(nd,1e-9))
    x=p_gl[ri]+t[:,None]*d_gl[ri]-P; u=(x*e1).sum(-1); v=(x*e2).sum(-1)
    inside_neg=(nd<-1e-6)&(t>0)&((u*u+v*v)<=rr*rr); inside_pos=(nd>1e-6)&(t>0)&((u*u+v*v)<=rr*rr); inside=inside_neg
    print("local boundary inside(nd<0) frac",float(inside_neg.float().mean()),"inside(nd>0)",float(inside_pos.float().mean()),"nd mean",float(nd.mean()),"t mean",float(t.mean()))
    q=0
    print("-- one local entry --")
    ri0,ki0=int(ri[q]),int(ki[q]); g0=int(idx[ri0,ki0])
    oo=p_gl[ri0].cpu().numpy(); dd=d_gl[ri0].cpu().numpy(); cc=centers[g0].cpu().numpy(); ss=scales[g0].cpu().numpy()
    print("g",g0,"c",np.round(cc,4),"sigma",np.round(ss,5),"o",np.round(oo,4),"d",np.round(dd,4))
    tpk=-((oo-cc)@(dd))/max(float(dd@dd),1e-30); cl=oo+tpk*dd-cc
    print("closest distance",float(np.linalg.norm(cl)),"3sigma",float(3*ss.max()))
    print("o_l",np.round((oo-cc)/ss,2),"d_l",np.round(dd/ss,2),"t_peak",tpk)
    ol=(torch.tensor(oo-cc,dtype=torch.float64,device="cuda")/torch.tensor(ss,dtype=torch.float64,device="cuda"))
    dl=(torch.tensor(dd,dtype=torch.float64,device="cuda")/torch.tensor(ss,dtype=torch.float64,device="cuda"))
    th0,val0=sup.hit(ol[None,:],dl[None,:]); print("sup hit",th0,val0)
