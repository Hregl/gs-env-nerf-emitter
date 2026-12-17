"""Reference classifier and linear-raw diagnostics. All inputs are COMPRESSED ACTIVE rows.
Never infer emitter rows from a pixel's GT foreground mask.
"""
import numpy as np

# Each digit toggles one disjoint set of paths from J to N.
BITS={'J':(0,0,0),'JB':(1,0,0),'JR':(0,1,0),'JE':(1,1,0),
      'JC':(0,0,1),'JBC':(1,0,1),'JRC':(0,1,1),'JEC':(1,1,1)}
LEDGER=('I_obj','I_cam','B','R_shell','R_other','C_blocked','C_shell','C_other')

def _bool(x,shape,name):
    v=np.asarray(x)
    if v.dtype!=bool or v.shape!=shape:raise ValueError((name,v.shape,v.dtype))
    return v

def classify(inside,obj,ids,valid,keep,near_first=4605,n_total=4618):
    """Rows gathered in the order in which the J kernel was called, after fallback.
    For Head only. Check the actual near_global and shell_global tables at startup.
    The mixed operator's 'inside' and the native J 'keep' are distinct.
    """
    ids=np.asarray(ids)
    if ids.ndim!=2 or ids.shape[1]!=2 or ids.dtype.kind not in 'iu':raise ValueError('global ids')
    n=len(ids)
    i=_bool(inside,(n,),'inside')
    o=_bool(obj,(n,),'obj')
    v=_bool(valid,(n,2),'valid')
    k=_bool(keep,(n,),'keep')
    if np.any(v & ((ids<0)|(ids>=n_total))) or np.any(v[:,1]&~v[:,0]):
        raise ValueError('invalid hit id/order')
    h=(v & (ids>=near_first)).any(1)
    s=(v & (ids<near_first)).any(1)
    if np.any(v[:,0]&v[:,1]&(ids[:,0]==ids[:,1])):raise ValueError('duplicate hit')
    blocked=h & ~k
    pure=s & ~h
    other=~(blocked|pure)
    E=~i & o
    C=~i & ~o
    out=dict(I_obj=i&o,I_cam=i&~o,B=E&blocked,R_shell=E&pure,R_other=E&other,
             C_blocked=C&blocked,C_shell=C&pure,C_other=C&other)
    if not np.all(sum(a.astype(np.uint8) for a in out.values())==1):raise ValueError('partition')
    out.update(E=E,C=C,R=E&~blocked,near=h,has_shell=s,no_hit=~h&~s,
               B_with_shell=E&blocked&s,B_no_shell=E&blocked&~s,
               outside_near_kept=(~i)&h&k,inside_blocked=i&blocked)
    return out

def select_N(tag,p):
    b,r,c=BITS[tag]
    sel=np.zeros_like(p['E'],dtype=bool)
    for use,name in ((b,'B'),(r,'R'),(c,'C')):
        if use:sel |= p[name]
    return sel

def route(tag,p,J,N):
    """Small-batch oracle. For large runs query N only on selected indices."""
    J,N=map(np.asarray,(J,N))
    pick=select_N(tag,p)
    if J.shape!=N.shape or J.shape!=(len(pick),3):raise ValueError('emitter RGB shape')
    return np.where(pick[:,None],N,J)

def yledger(groups,Tpre,N,J):
    """Use only with identical rows and a real, immutable pre-light snapshot.
    A full N on corresponding samples is needed for any claimed absY statistic.
    """
    if not (Tpre.shape==N.shape==J.shape==(len(groups['E']),3)):raise ValueError('ledger')
    w=np.asarray(Tpre,float)*(np.asarray(N,float)-np.asarray(J,float))
    if not np.isfinite(w).all():raise ValueError('radiance')
    y=w@np.array([.2126,.7152,.0722])
    return {k:dict(n=int(m.sum()),absY=float(np.abs(y[m]).sum()),signedY=float(y[m].sum()),
                   nonzero_transport=int(np.count_nonzero(m & np.any(Tpre!=0,axis=1))))
            for k,m in groups.items()}

def sse_split(J,JB,JR,JE,target,mask):
    """Linear RGB only. Supports one frame/seed, including mixed and pure-object pixels."""
    imgs=[np.asarray(t) for t in (J,JB,JR,JE,target)]
    shape=imgs[0].shape
    if len(shape)<2 or shape[-1]!=3 or any(t.shape!=shape for t in imgs):raise ValueError('shape')
    mask=_bool(mask,shape[:-1],'pixel mask')
    if not mask.any():return None
    a,b,c,y,g=[t[mask].astype(float) for t in imgs]
    r=a-g; x=b-a; z=c-a; d=y-a; u=d-x-z
    dot=lambda f,h:float(np.sum(f*h))
    bx=2*dot(r,x)+dot(x,x)
    rz=2*dot(r,z)+dot(z,z)
    cross=2*dot(x,z)
    correction=2*dot(r+x+z,u)+dot(u,u)
    delta=dot(y-g,y-g)-dot(r,r)
    err=delta-(bx+rz+cross+correction)
    allv=np.array([delta,err,bx,rz,cross,correction])
    if not np.isfinite(allv).all():raise ValueError('nonfinite SSE')
    return dict(n_pixels=len(a),baseline=dot(r,r),delta=delta,
                linear_B=2*dot(r,x),square_B=dot(x,x),linear_R=2*dot(r,z),square_R=dot(z,z),
                cross=cross,phi_B=bx+cross/2,phi_R=rz+cross/2,correction=correction,
                residual_L1=float(np.abs(u).sum()),
                relative_to_effect=float(np.abs(u).sum()/max(1e-30,np.abs(x).sum()+np.abs(z).sum())),
                algebra_error=err)
