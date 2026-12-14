import sys, numpy as np, torch, time
sys.path.insert(0, r"D:/projPaperNew/experiments")
import head_light59 as HL
host = sys.argv[1]
t0=time.time()
d = HL.setup_host(host, attach_nerf=(host=="gs"))
print("host",host,"loaded",time.time()-t0,"step",d["step"],"nerf_step",d["nerf_step"])
env = d["env"]
print("env type",type(env).__name__,"gs_env",env.gs_env is not None,"op",getattr(env,"nerf_emitter_op",None) is not None,"camera_idx",getattr(env,"camera_idx",None),"gs_scale",env.gs_scale)
print("world_transform matrix", np.asarray(env.world_transform().matrix).reshape(4,4))
print("gs_cfg", env.gs_cfg)
from gs_env.shell_cuda import get_shell
from gs_env import fast_query as fq
import importlib
qc = get_shell(env.gs_env, fq.BOUNDARY)
print("shell near_global", qc.near_global[:20].tolist(), "n", len(qc.near_global), "shell n", qc.n_s)
print("near cen ids", qc.near_global.tolist())
print("sdf type", type(d["pipeline"].sdf_object).__name__, "integrator sdf", d["scene"].integrator().sdf is not None)
# sdf eval at a random world point and at first origin
from emitters.vMF import VonMisesFisherEmitter
orig_gs = VonMisesFisherEmitter.eval
# sample one frame sensor and a few rays? just print W per frame later
print("dm files", len(d["dm"].mi_train_dataparser_outputs.image_filenames))
