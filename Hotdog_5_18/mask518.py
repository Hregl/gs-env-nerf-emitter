"""Training-only mask injection. No import of the renderer at module load."""
from pathlib import Path
import json, os
import numpy as np
from audit518 import TRAIN, need, sha, digest, save

def area_mask(src,h,w):
    # Same foreground convention as read_train_image_mask in hotdog_light516r.
    m=np.asarray(src)
    need(m.shape[:2]==(512,512) and m.dtype==np.uint8,'expected 8-bit 512 PNG')
    if m.ndim==3:
        need(m.shape[2] in (1,3,4) and (m[...,:3]==m[...,:1]).all(),'ambiguous mask channels')
        m=m[...,0]
    need(m.ndim==2 and h>0 and w>0 and 512%h==512%w==0,'film/mask layout')
    y=(m>127).astype(np.float32)
    need(0<y.mean()<1,'constant training mask')
    a=y.reshape(h,512//h,w,512//w).mean((1,3))
    need(abs(float(a.mean()-y.mean()))<1e-6,'coverage lost')
    return np.ascontiguousarray(a[...,None])
def load_mask(root,stem,hashes,h,w):
    need(stem in TRAIN and stem in hashes,'non-training frame '+stem)
    p=Path(root)/'masks'/(stem+'.png')
    need(sha(p)==hashes[stem][1],('mask drift',stem))
    import cv2
    return area_mask(cv2.imread(str(p),cv2.IMREAD_UNCHANGED),h,w)
def iou_alpha(x,y):
    a,b=np.asarray(x).squeeze(),np.asarray(y).squeeze()
    need(a.shape==b.shape and a.ndim==2 and np.isfinite(a).all(),'bad alpha')
    p=a>=.5
    q=b>=.5
    need(p.any() and not p.all() and q.any(),'constant alpha / GT')
    return float((p&q).sum()/(p|q).sum())
def to_float(v):
    if hasattr(v,'detach'): v=v.detach().cpu().numpy()
    return float(np.asarray(v).reshape(-1)[0])
class Hook:
    def __init__(self,arm,log,data,hashes,probe=False):
        self.enabled=arm=='HUM'
        self.log=Path(log)
        self.data=data
        self.hashes=hashes
        self.probe=probe
        self.buf=[]
        self.count=0
    def start(self,pipeline):
        p=pipeline.config
        need(not p.datamanager.dataparser.load_mask and not p.use_internal_mask
             and not p.use_occlusion_image,'unexpected base mask/occlusion')
        need(pipeline.opt_config.batch_size==6,'batch')
        if self.enabled:
            # Only the active mask-loss branch sees this value.
            p.mask_loss_mult=10.0
        self.fn=getattr(pipeline.opt_config.mask_loss,'__name__',None)
        need(self.fn=='multiscale_l1',('mask function',self.fn))
        original=pipeline.get_train_loss_dict
        def observe(step,*args,**kw):
            outputs,losses,metrics=original(step,*args,**kw)
            if step==2000 or step>=2310:
                need(len(outputs)==len(self.buf)==6,'model output count')
                for slot,z in zip(self.buf,outputs):
                    need(int(z['index'])==slot['index'],'mask index')
                    y=load_mask(self.data,slot['stem'],self.hashes,slot['h'],slot['w'])
                    pred=np.array(z['mask']).squeeze()
                    slot['iou']=iou_alpha(pred,y)
                    slot['mask_mae']=float(np.abs(pred-y.squeeze()).mean())
            return outputs,losses,metrics
        pipeline.get_train_loss_dict=observe
        if self.probe:
            os.environ.update(PAIR_GRAD_DIAG='1',PAIR_GRAD_DIAG_STEPS='0',
                              PAIR_GRAD_DIAG_DIR=str(self.log/'diag'))
    def attach(self,batch,meta):
        need('mask' not in batch,'mask already present in control')
        need(meta['image_idx']==meta['batch_image_idx'],'image index mismatch')
        stem=meta['stem']
        need(stem in TRAIN,'invalid frame')
        w,h=meta['sensor_film_size']
        im=batch['image']
        need(tuple(im.shape)==(h,w,3),('image shape',im.shape,h,w))
        rec={'index':meta['image_idx'],'stem':stem,'h':h,'w':w,'mask_attached':self.enabled}
        out=batch
        if self.enabled or self.probe:
            y=load_mask(self.data,stem,self.hashes,h,w)
            rec.update(coverage=float(y.mean()),mask_digest=digest(y.tobytes()))
            if self.enabled:
                import torch
                out=dict(batch,mask=torch.from_numpy(y).to(device=im.device))
                need('mask' not in batch and out['image'] is im,'cache/RGB mutation')
        self.buf.append(rec)
        return out
    def step(self,step,losses):
        need(step==2000+self.count and len(self.buf)==6,'MI sequence')
        need(('mask_loss' in losses)==self.enabled,('mask branch',list(losses)))
        v=to_float(losses['view_loss'])
        m=to_float(losses.get('mask_loss',0))
        need(np.isfinite([m,v]).all() and (m>0 if self.enabled else m==0),'invalid mask loss')
        row=dict(step=step,view_loss=v,mask_loss=m,slot=self.buf,loss_fn=self.fn)
        with (self.log/'loss518.jsonl').open('a',encoding='utf8') as f:
            print(json.dumps(row,allow_nan=False),file=f)
        self.buf=[]
        self.count+=1
def grad_report(a,b,m):
    a,b,m=[np.asarray(x,float).ravel() for x in (a,b,m)]
    need(a.shape==b.shape==m.shape and np.isfinite([a,b,m]).all(),'gradients')
    scale=max(np.linalg.norm(a),1e-20)
    return dict(repeat=float(np.linalg.norm(a-b)/scale),
                mask=float(np.linalg.norm(a-m)/scale),base_norm=float(np.linalg.norm(a)))
def probe_result(paths):
    roots=[Path(x) for x in paths]
    d=[p/'diag'/'step0' for p in roots]
    def arr(n): return [np.load(p/n,allow_pickle=False) for p in d]
    out={}
    for name,f in [('sdf','SamplingIntegrator_sdf_data_grad.npy'),
                   ('rho','diffuse-bsdf_reflectance_volume_data_grad.npy')]:
        out[name]=grad_report(*arr(f))
    x,y=out['sdf'],out['rho']
    need(x['base_norm']>0 and y['base_norm']>0,'empty control gradient')
    out['sdf_changed']=x['mask']>max(1e-6,5*x['repeat'])
    out['rho_direct_ok']=y['mask']<=max(1e-4,5*y['repeat'])
    out['pass']=bool(out['sdf_changed'] and out['rho_direct_ok'])
    return out
