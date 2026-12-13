# Copyright 2022 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
A pipeline that optimize both mitsuba sdf and nerf since a few iterations.
"""
from __future__ import annotations

import functools
import os
import pathlib
from pathlib import Path
from collections import OrderedDict
from dataclasses import dataclass, field
from time import time
from typing import Literal, Type, Optional, Dict, Any, List, cast

import drjit as dr
import imageio.v3 as iio
import mitsuba as mi
import numpy as np
import torch
from jaxtyping import Float
from rich.progress import Progress, TextColumn, BarColumn, TimeElapsedColumn, MofNCompleteColumn
from torch import Tensor
from torch.autograd import forward_ad
from torch.cuda.amp.grad_scaler import GradScaler

import losses
import redistancing
import regularizations as reg
from configs import get_config
from constants import SDF_DEFAULT_KEY_P, ENV_DEFAULT_KEY, NERF_DEFAULT_KEY
from emitters import register_emitters
from emitters.env_emitter_op import env_emitter_op
from emitters.nerf_emitter_op import nerf_emitter_op
from emitters.nerf_op import torch_to_drjit, get_ray_bundle, pad_gather, pad_scatter, scatter_camera_idx
from fd_util import eval_forward_gradient, mi_create_cube_sdf
from integrators import import_integrators
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManager
from nerfstudio.data.scene_box import CropMode
from nerfstudio.engine.callbacks import TrainingCallbackAttributes, TrainingCallback, TrainingCallbackLocation
from nerfstudio.exporter.tsdf_utils import TSDF
from nerfstudio.model_components.mi_sensor_generators import MitsubaSensorGenerator
from nerfstudio.path_guiding import get_path_guiding_class
from nerfstudio.path_guiding.path_guiding import PathGuiding
from nerfstudio.pipelines.base_pipeline import VanillaPipeline, VanillaPipelineConfig
from nerfstudio.utils import profiler, comms
from nerfstudio.utils.colormaps import ColormapOptions, linear_to_srgb_torch
from nerfstudio.utils.decorators import check_main_thread
from nerfstudio.utils.mi_gl_conversion import mi2gl_left, gl2mi_left, torch_scale_shifted_gl2mi
from nerfstudio.utils.mi_util import render_aggregate, divide_spp, clear_memory, disable_aabb
from nerfstudio.utils.poses import to4x4
from nerfstudio.utils.render_utils import render_trajectory_video, CropData, indices_by_rank
from nerfstudio.utils.rich_utils import CONSOLE
from nerfstudio.utils.writer import GLOBAL_BUFFER
from opt_configs import get_opt_config
from util import set_sensor_res, atleast_4d
from variables import VolumeVariable, SdfVariable


def _dr_linear_to_srgb(x):
    """Elementwise linear -> sRGB on a Dr.Jit array (clamped to [0, 1])."""
    x = dr.clamp(x, 0.0, 1.0)
    return dr.select(x <= 0.0031308, 12.92 * x,
                     1.055 * dr.power(x, 1.0 / 2.4) - 0.055)


def _read_train_mask(datamanager, img_index, shape):
    """GT foreground mask for a training image (data/.../masks/<stem>.png)."""
    try:
        files = datamanager.mi_train_dataparser_outputs.image_filenames
        p = pathlib.Path(str(files[int(img_index)]))
        mp = p.parent.parent / 'masks' / (p.stem + '.png')
        import cv2
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m is None:
            return None
        h, w = int(shape[0]), int(shape[1])
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
        return mi.TensorXf((m.astype(np.float32) / 255.0)[..., None])
    except Exception:
        return None


@dataclass
class MitsubaSdfPipelineConfig(VanillaPipelineConfig):
    """Dynamic Batch Pipeline Config"""

    _target: Type = field(default_factory=lambda: MitsubaSdfPipeline)
    takeover_step: int = 30000
    """Step to use Mitsuba SDF"""
    mi_opt_config_name: str = 'principled-12-relativel1-hqq'
    """Optimization configurations to run"""
    mi_config_name: str = 'warponemis'
    """Method to be used for the optimization. Default: warponemis"""
    llvm: bool = False
    """Force use of LLVM (CPU) mode instead of CUDA/OptiX. This can be useful if compilation times using OptiX are too long."""
    verbose: bool = False
    """Print additional log information"""
    load_mean_step: int = 30511
    """The step to load mean parameters"""
    light_pc_cnt: int = 32768
    """Only preserve this amount of light point cloud when building emitter proposal"""
    override_trainer_config: bool = False
    """Whether it overrides trainer's configs at takeover_step"""
    no_update_nerf: bool = False
    """Do no update nerf when joint optimization"""
    spp_per_batch: int = 256
    """Number of spp per batch, to avoid MLE"""
    detach_op: bool = False
    """Whether it detaches the nerf emitter op"""
    emitter_once: bool = False
    """Only build emitter proposal at the start of the inverse rendering"""
    gs_env_checkpoint: Optional[Path] = None
    """Gaussian-splat environment checkpoint; when set, the vMF emitter's
    eval() queries L_GS(x, w) via gs_env.bridge instead of the NeRF emitter."""
    env_map_path: Optional[Path] = None
    """When set, the environment light is this HDR map instead of the NeRF
    field, read with the authors' equirect lookup
    (u = atan2(v.x, -v.z)/2pi, v = acos(v.y)/pi, v = world2cam(-si.wi)).
    Used for the native-GT-map arm of the paired light comparison; mutually
    exclusive with gs_env_checkpoint."""
    render_internal_mask: bool = False
    """Export object mask rendered by NeRF to improve shape convergence"""
    use_internal_mask: bool = False
    """Use object mask rendered by NeRF to improve shape convergence"""
    mask_loss_mult: float = 10.0
    """Mask loss multiplier."""
    view_loss_mult: float = 1.0
    """View loss multiplier."""
    hide_emitters: bool = False
    """Whether hide emitters when Mitsuba rendering"""
    tsdf_batch_size: int = 10
    """How many depth images to integrate per batch."""
    use_tsdf_init: bool = True
    """Whether uses tsdf init (if using mask loss)"""
    save_mask: bool = False
    """Whether output masks"""
    save_envmap: bool = False
    """Whether output environment maps"""
    envmap_last_save_exr: bool = True
    """Save last iter envmap as exr"""
    mi_loss_type: Optional[str] = None
    """Render loss type"""
    mi_learning_rate: Optional[float] = None
    """Mitsuba SDF learning rate"""
    texture_lr: Optional[float] = None
    """Mitsuba texture learning rate"""
    laplacian_loss_mult: Optional[float] = None
    """Laplacian loss multiplier"""
    texture_laplacian_loss_mult: Optional[float] = None
    """Texture Laplacian loss multiplier"""
    redistance_freq: Optional[int] = None
    """Redistance frequency"""
    mask_optimizer: bool = True
    """Whether it uses SparseAdam"""
    voxel_upsample_iter: Optional[List[int]] = None
    """Voxel upsample iter"""
    image_upsample_iter: Optional[List[int]] = None
    """Image upsample iter"""
    mi_res_x: Optional[int] = None
    """Mitsuba resolution x"""
    mi_res_y: Optional[int] = None
    """Mitsuba resolution y"""
    mi_batch_size: Optional[int] = None
    """How many images to render in an iteration"""
    sdf_res: Optional[int] = None
    """Mitsuba SDF resolution"""
    save_voxel_path: Optional[pathlib.Path] = None
    """Save voxel to the specific path"""
    save_voxel_inplace: bool = True
    """Save TSDF inited SDF voxel at output dir"""
    load_voxel_path: Optional[pathlib.Path] = None
    """Load voxel at specific path"""
    adaptive_learning_rate: Optional[bool] = None
    """Mitsuba use LR decay"""
    tsdf_res: int = 256
    """TSDF voxel resolution when init"""
    spp: Optional[int] = None
    """Number of spp, to avoid MLE"""
    mesh_xml_path: Optional[pathlib.Path] = None
    """Mesh XML Path, if enabled, will not use SDF but use mesh instead"""
    emitter_xml_path: Optional[pathlib.Path] = None
    """Override emitter scene path"""
    sdf_cube_size: Optional[float] = None
    """Override sdf voxel with a cube"""
    roughness_override: Optional[float] = None
    """Override roughness"""
    albedo_override: Optional[List[float]] = None
    """Override albedo"""
    primal_spp_mult: Optional[int] = None
    """Override primal spp multiplier"""
    adjoint_sampling_strategy: Literal['primal'] = 'primal'
    """What emitter sampling strategy we use in adjoint rendering?"""
    guiding_type: Literal['vmf', 'env', 'emitter_xml'] = 'vmf'
    """Path guiding type"""
    guiding_mis_compensation: bool = True
    """Whether it enables mis compensation when training path guiding"""
    query_emitter_index: Optional[int] = None
    """The emitter index to visualize, -1 means scene.environment()"""
    sdf_position: Optional[List[float]] = None
    """Specify sdf position"""
    render_side_each_iter: bool = False
    """Render a side image every iteration"""
    padding_size: Optional[float] = None
    """Bounding box padding size"""
    curvature_spp: int = 2
    """Number of samples per pixel when computing curvature loss"""
    curvature_loss_mult: float = 0.05
    """Curvature loss multiplier"""
    curvature_epsilon: float = 1e-3
    """Radius when selecting neighbors"""
    power_of_two: bool = False
    """Whether it performs M = ⌊log2(N + 1)⌋ iterations with power-of-two sample counts. 
    This approach was initially proposed by Müller et al. [2017] to limit the impact 
    of initial high-variance estimates on the final image."""
    use_visibility: Optional[bool] = None
    """Whether it uses visibility in direct integrator"""
    render_occlusion: bool = False
    """Whether it renders the RGBA images depicting occlusion in front of cameras"""
    use_occlusion_image: bool = False
    """Load occlusion image and composite it during Mitsuba rendering"""
    bbox_constraint: bool = True
    """Whether to constraint sdf inside the bbox"""
    occlusion_load_dir: Optional[pathlib.Path] = None
    """Which directory to load occlusion and background images"""
    envmap_lr: Optional[float] = None
    """Set environment map learning rate"""
    rough_init_value: Optional[float] = None
    """Override the roughness initial value in Mitsuba"""
    use_nerf_render: bool = False
    """Use NeRF's render_camera_outputs instead of Mitsuba"""
    disable_build_emitter_proposal: bool = False
    """Disable build emitter proposal"""
    crop_bbox: bool = True
    """Whether it crops the object bbox when rendering light images"""
    primal_threshold: float = 1.0
    """Ignore point clouds whose brighness is lower than the threshold"""
    adjoint_threshold: float = 10.0
    """Ignore point aclouds whose gradient is lower than the threshold"""
    ray_source: Literal["spherical", "training"] = 'training'
    """Whether we use training images to obtain ray proposal"""
    equalize: bool = False
    """Equalize point cloud to ease GMM clustering"""
    equalize_base: float = 10.0
    """Minimum equalize weight"""
    ignore_weight: bool = False
    """Ignore luminance weight in importance sampling"""
    steps_per_build_proposal: int = 10
    """How often should the emitter proposal being built"""
    override_eval_images_metrics: bool = False
    """override the default get_average_eval_image_metrics"""
    mesh_path: Optional[pathlib.Path] = None
    """mesh directory path passed to mitsuba xml to load mesh"""
    mesh_type: Literal['diffuse', 'principled'] = 'principled'
    """mesh type in mesh_path"""
    denoise: bool = False
    """Use Optix denoiser when render_camera_outputs"""
    apply_rotation_camera_file: bool = False
    """Apply rotater rotations even if using a camera file"""


class MitsubaSdfPipeline(VanillaPipeline):
    """Pipeline with logic for changing the number of rays per batch."""

    config: MitsubaSdfPipelineConfig

    def takeover_backward(self, step):
        return step >= self.config.takeover_step

    def set_trainer(self, trainer: 'Trainer'):
        super().set_trainer(trainer)

    def __init__(
            self,
            config: MitsubaSdfPipelineConfig,
            device: str,
            test_mode: Literal["test", "val", "inference"] = "val",
            world_size: int = 1,
            local_rank: int = 0,
            grad_scaler: Optional[GradScaler] = None,
            mixed_precision: bool = False,
    ):
        super().__init__(config, device, test_mode, world_size, local_rank, grad_scaler, mixed_precision)
        self.torch_mi2gl_left = torch.from_numpy(mi2gl_left).float().to(self.device)
        self.torch_gl2mi_left = torch.from_numpy(gl2mi_left).float().to(self.device)
        self.scene_scale = self.datamanager.train_dataparser_outputs.dataparser_scale
        self.rotater = getattr(self.datamanager, 'rotater', None)

        self.mi_config = get_config(self.config.mi_config_name)

        def filter_none(d):
            res = {}
            for k, v in d.items():
                if isinstance(v, tuple):
                    f, v = v
                else:
                    f = None
                if v is not None:
                    res[k] = f(v) if f is not None else v
            return res

        self.opt_config, unused_args = get_opt_config(self.config.mi_opt_config_name, cmd_args=filter_none({
            'sdf_res': self.config.sdf_res,
            'upsample_iter': self.config.voxel_upsample_iter,
            'tex_upsample_iter': self.config.voxel_upsample_iter,
            'rough_upsample_iter': self.config.voxel_upsample_iter,
            'learning_rate': self.config.mi_learning_rate,
            'texture_lr': self.config.texture_lr,
            'loss': (lambda x: getattr(losses, x), self.config.mi_loss_type),
            'resx': self.config.mi_res_x,
            'resy': self.config.mi_res_y,
            'render_upsample_iter': self.config.image_upsample_iter,
            'use_multiscale_rendering': (lambda x: str(len(x) > 0), self.config.image_upsample_iter),
            'batch_size': self.config.mi_batch_size,
            'adaptive_learning_rate': (lambda x: str(x), self.config.adaptive_learning_rate),
            'bbox_constraint': (lambda x: str(x), self.config.bbox_constraint),
            'envmap_lr': self.config.envmap_lr,
            'rough_init_value': self.config.rough_init_value,
        }))
        assert len(unused_args) == 0

        # apply optimization configs
        if self.config.spp is not None:
            self.mi_config.spp = self.config.spp
        else:
            self.config.spp = self.mi_config.spp
        if self.config.primal_spp_mult is not None:
            self.mi_config.primal_spp_mult = self.config.primal_spp_mult
        else:
            self.config.primal_spp_mult = self.mi_config.primal_spp_mult
        self.config.mask_optimizer = self.config.mask_optimizer
        for variable in self.opt_config.variables:
            if isinstance(variable, SdfVariable):
                variable.regularizer = functools.partial(reg.eval_discrete_laplacian_reg,
                                                         sparse=self.config.mask_optimizer)
                if self.config.laplacian_loss_mult is not None:
                    variable.regularizer_weight = self.config.laplacian_loss_mult
            elif isinstance(variable, VolumeVariable):
                variable.regularizer = functools.partial(reg.eval_discrete_laplacian_reg,
                                                         sparse=self.config.mask_optimizer)
                if self.config.texture_laplacian_loss_mult is not None:
                    variable.regularizer_weight = self.config.texture_laplacian_loss_mult
            if hasattr(variable, 'redistance_freq') and self.config.redistance_freq is not None:
                setattr(variable, 'redistance_freq', self.config.redistance_freq)

        self._ddp_cd = 0
        self._step = -1

        import sensors.spherical_sensor  # noqa
        # other processes also need to know mitsuba sensors
        self.init_mitsuba()

    @check_main_thread
    def init_mitsuba(self):
        import_integrators()
        register_emitters()

        use_llvm = self.config.llvm or not ('cuda_ad_rgb' in mi.variants())
        mi.set_variant('llvm_ad_rgb' if use_llvm else 'cuda_ad_rgb')

        ASSET_PATH = './differentiable-sdf-rendering/assets'

        if self.config.emitter_xml_path is not None:
            CONSOLE.log('Overriding guiding_type to emitter_xml')
            self.config.guiding_type = 'emitter_xml'  # for now, always change to an envmap emitter

        path_guiding_type = get_path_guiding_class(self.config.guiding_type)

        mts_args = {
            'hide_emitters': self.config.hide_emitters,
            'guiding_mis_compensation': self.config.guiding_mis_compensation,
            'use_bbox_sdf': not self.config.bbox_constraint,
        }
        mts_args.update(path_guiding_type.mts_args(self, ASSET_PATH))
        if self.config.query_emitter_index is not None:
            mts_args.update({
                'query_emitter_index': self.config.query_emitter_index,
            })
        if self.config.padding_size is not None:
            mts_args.update({
                'padding_size': self.config.padding_size,
            })
        if self.config.mesh_xml_path is not None:
            mts_args.update({
                'extra_mesh_file': os.path.relpath(self.config.mesh_xml_path, ASSET_PATH),
            })
        if self.config.mesh_path is not None:
            mts_args.update({
                'mesh_path': self.config.mesh_path,
                'extra_mesh_file': os.path.relpath(
                    {
                        'diffuse': 'differentiable-sdf-rendering/assets/objects/diffuse_mesh.xml',
                        'principled': 'differentiable-sdf-rendering/assets/objects/principled_mesh.xml',
                    }[self.config.mesh_type], ASSET_PATH),
            })

        self.sdf_scene = mi.load_file(f'{ASSET_PATH}/sdf_scene.xml',
                                      integrator=self.mi_config.integrator,
                                      parallel=self.mi_config.use_parallel_loading,
                                      main_bsdf_name=self.opt_config.main_bsdf_name,
                                      **mts_args)
        self.sdf_object = self.sdf_scene.integrator().sdf
        if self.config.mesh_xml_path is not None or self.config.mesh_path is not None:
            self.sdf_backup_object = self.sdf_object  # keep a reference to the object so that it is not destructed
            self.sdf_object = self.sdf_scene.integrator().sdf = None
        else:
            self.sdf_scene.integrator().warp_field = self.mi_config.get_warpfield(self.sdf_object)
            assert any('_sdf_' in shape.id() for shape in
                       self.sdf_scene.shapes()), "Could not find a placeholder shape for the SDF"
        if self.config.use_visibility is not None and hasattr(self.sdf_scene.integrator(), 'use_visibility'):
            self.sdf_scene.integrator().use_visibility = self.config.use_visibility
        self.path_guiding: PathGuiding = path_guiding_type(self.sdf_scene, self.mi_config,
                                                           self.config.adjoint_sampling_strategy, ASSET_PATH)

        self.params = mi.traverse(self.sdf_scene)
        if self.config.sdf_position is not None:
            self.params[SDF_DEFAULT_KEY_P] = mi.Vector3f(*self.config.sdf_position)
            self.params.update()
        self.params.keep(self.opt_config.param_keys + [NERF_DEFAULT_KEY])

        self.opt = mi.ad.Adam(lr=self.opt_config.learning_rate, params=self.params,
                              mask_updates=self.opt_config.mask_optimizer)
        self.opt_config.initialize(self.opt, self.sdf_scene)
        CONSOLE.log(
            f"MI lr init: base={self.opt_config.learning_rate} "
            f"texture={getattr(self.opt_config, 'texture_lr', None)} "
            f"adaptive={getattr(self.opt_config, 'adaptive_learning_rate', None)}")
        if NERF_DEFAULT_KEY in self.opt:
            dr.enable_grad(self.opt[NERF_DEFAULT_KEY])
        if SDF_DEFAULT_KEY_P in self.opt and self.config.sdf_position is not None:
            self.opt[SDF_DEFAULT_KEY_P] = mi.Vector3f(*self.config.sdf_position)
        self.params.update(self.opt_config.get_param_dict(self.opt))
        self.register_buffer('seed', torch.tensor(0, dtype=torch.int64))

        if hasattr(self.sdf_scene.environment(), 'set_op'):
            self.sdf_scene.environment().set_op(
                functools.partial(nerf_emitter_op,
                                  pipeline=self,
                                  torch_mi2gl_left=self.torch_mi2gl_left,
                                  scene_scale=self.scene_scale,
                                  path_guiding=self.path_guiding,
                                  rotater=self.rotater)
            )
            self.sdf_scene.environment().detach_op = self.config.detach_op

        if self.config.env_map_path is not None and self.config.emitter_xml_path is None:
            assert self.config.gs_env_checkpoint is None,                 'env_map_path and gs_env_checkpoint are mutually exclusive'
            import types as _types
            import cv2 as _cv2
            import numpy as _np
            import drjit as _dr
            _map_img = _cv2.imread(str(self.config.env_map_path),
                                   _cv2.IMREAD_UNCHANGED)[:, :, ::-1].astype(_np.float64)
            # seam fix, as MyEnvironmentMapEmitter.parameters_changed does
            _map_img[:, 0] = _map_img[:, -1] = 0.5 * (_map_img[:, 0] + _map_img[:, -1])
            _ry, _rx = _map_img.shape[:2]

            def _env_map_eval(em, si, active=True):
                v = em.world_transform().inverse().transform_affine(-si.wi)
                u = (_np.asarray(_dr.atan2(v.x, -v.z)) * (0.5 / _np.pi)
                     - 0.5 / (_rx - 1)) % 1.0
                vv = _np.asarray(_dr.safe_acos(v.y)) / _np.pi
                uv = _np.stack([u, vv], 1) * _np.array([_rx - 1, _ry - 1])
                pp = _np.minimum(uv.astype(_np.int64), _np.array([_rx - 2, _ry - 2]))
                w1 = uv - pp
                w0 = 1 - w1
                out = (w0[:, 0:1] * w0[:, 1:2] * _map_img[pp[:, 1], pp[:, 0]]
                       + w1[:, 0:1] * w0[:, 1:2] * _map_img[pp[:, 1], pp[:, 0] + 1]
                       + w0[:, 0:1] * w1[:, 1:2] * _map_img[pp[:, 1] + 1, pp[:, 0]]
                       + w1[:, 0:1] * w1[:, 1:2] * _map_img[pp[:, 1] + 1, pp[:, 0] + 1])
                return mi.Color3f(out[:, 0].astype(_np.float32),
                                  out[:, 1].astype(_np.float32),
                                  out[:, 2].astype(_np.float32))

            _env = self.sdf_scene.environment()
            # Class-level patch: instance attribute assignment on the nanobind
            # widget does not take effect for calls made from the integrator.
            _cls = type(_env)
            _cls.eval = _env_map_eval
            CONSOLE.log(f'Environment light: native map {self.config.env_map_path} '
                        f'({_rx}x{_ry}, mean {_map_img.mean(0).round(3).tolist()}, '
                        f'max {_map_img.max(0).round(1).tolist()}) via the authors lookup')

        if (self.config.gs_env_checkpoint is not None
                and hasattr(self.sdf_scene.environment(), 'set_gs')):
            import torch as _torch
            from gs_env.gaussians import GaussianEnv
            from gs_env.query import QueryConfig
            import os as _os
            _ck_path = _os.environ.get('GS_ENV_CHECKPOINT') or str(self.config.gs_env_checkpoint)
            ck = _torch.load(_ck_path, weights_only=False)
            dev = 'cuda' if 'cuda' in mi.variant() else 'cpu'
            if isinstance(ck, dict) and ck.get('kind') == 'probe':
                # K-probe spatially varying light prototype (diagnostic): the
                # emitter evaluates L(x, w) = sum_k w_k(x) L_k(w), no angular
                # index (the per-probe tables are direction lookups).
                from gs_env.probe_light import load_probe
                probe = load_probe(_ck_path, device=dev)
                qcfg = QueryConfig(max_depth=int(_os.environ.get('GS_MAX_DEPTH', '3')),
                                   support='sigma3', chunk_size=int(os.environ.get('GS_QUERY_CHUNK', '8192')),
                                   fast_topk=True, candidate_k=0)
                self.sdf_scene.environment().set_gs(probe, qcfg, self.scene_scale, None)
                CONSOLE.log(f'GS probe light: K={probe.p.shape[0]} probes, '
                            f'ndir={probe.dir.shape[0]}, sigma={probe.sigma:.4f}, from {_ck_path}')
            else:
              gs = GaussianEnv(*(ck[k].to(dev) for k in
                                   ('centers', 'scales', 'quats', 'opacities', 'sh')))
              from gs_env.angular import AngularIndex
              max_depth = int(_os.environ.get('GS_MAX_DEPTH', '8'))
              cand_k = int(_os.environ.get('GS_CANDIDATE_K', '256'))
              qcfg = QueryConfig(max_depth=max_depth, support='sigma3',
                                 chunk_size=int(os.environ.get('GS_QUERY_CHUNK', '128')),
                                 fast_topk=True, candidate_k=cand_k)
              meta = ck.get('meta', {}) or {}
              n_far = meta.get('n_far', None)
              n_near = int(meta.get('n_near', 0) or 0)
              use_index = _os.environ.get('GS_NO_INDEX', '0') != '1'
              if use_index and n_far is not None and n_near > 0:
                  # mixed environment: the index arrays cover the full env (so
                  # per-Gaussian radii/support are correct); the bin lists are
                  # the far-shell prefilter plus the near lamp appended to every
                  # bin (AngularIndex.select uses each Gaussian's own radius)
                  index = AngularIndex(gs, (0.0, 0.0, 0.0),
                                       float(meta.get('radius', 10.0)), 0.6, support='sigma3')
                  _k_eff = min(index.k_bin, max(cand_k, index.k_req))
                  if _k_eff != cand_k:
                      CONSOLE.log(f'near-field index: candidate_k {cand_k} -> {_k_eff} '
                                  f'(k_req={index.k_req}, k_bin={index.k_bin}) for zero fallback')
                      cand_k = _k_eff
                      qcfg.candidate_k = cand_k
                  near_idx = _torch.arange(n_far, n_far + n_near, device=index.bin_lists.device)
                  bl = _torch.cat([index.bin_lists,
                                   near_idx[None].expand(index.bin_lists.shape[0], -1)], 1)
                  index.bin_lists = bl
                  index.bin_valid = bl >= 0
                  index.k_bin = bl.shape[1]
                  CONSOLE.log(f'GS mixed index: far k_bin {index.k_bin - n_near} '
                              f'+ near {n_near}, theta_max={index.theta_max:.4f}')
              elif use_index:
                  index = AngularIndex(gs, (0.0, 0.0, 0.0),
                                       float(meta.get('radius', 10.0)), 0.6, support='sigma3')
                  _k_eff = min(index.k_bin, max(cand_k, index.k_req))
                  if _k_eff != cand_k:
                      CONSOLE.log(f'near-field index: candidate_k {cand_k} -> {_k_eff} '
                                  f'(k_req={index.k_req}, k_bin={index.k_bin}) for zero fallback')
                      cand_k = _k_eff
                      qcfg.candidate_k = cand_k
              else:
                  index = None
              self.sdf_scene.environment().set_gs(gs, qcfg, self.scene_scale, index)
              CONSOLE.log(f'GS environment: {len(gs)} Gaussians from {_ck_path} '
                          f'(index={index is not None}, max_depth={max_depth}, candidate_k={cand_k}, '
                          f'chunk={qcfg.chunk_size})')
              # GS_TRAIN_LIGHT=1: let the near lamp's DC emission take part in
              # the inverse rendering (positions, scales, opacities and the
              # higher SH coefficients stay fixed).  The gradient arrives via
              # gs_env_op.LIGHT_GRAD; a torch Adam steps it once per update.
              self.light_opt = None
              self._gs = None
              self.light_mode = 'gain'
              if _os.environ.get('GS_FIT_LIGHT', '0') == '1':
                  # Image-based light fit: per-Gaussian DC emission optimised
                  # from the training images while the object is frozen
                  # (MI_FREEZE_OBJECT=1).  The gradient arrives via
                  # gs_env_op.LIGHT_GRAD (dL/dsh).
                  gs.sh.requires_grad_(True)
                  _C0 = 0.28209479177387814
                  self.light_rows = (0, len(gs))
                  self.light_mode = 'dc'
                  self.light_C0 = _C0
                  # radiance r0 * exp(g), r0 = 0.5 + C0*sh0; a relative
                  # parameterisation because the shell spans ~0.5..100.
                  self.light_r0 = (0.5 + _C0 * gs.sh[:, 0, :].detach()).clone()
                  self.light_dc = _torch.nn.Parameter(
                      _torch.zeros_like(self.light_r0))
                  self.light_opt = _torch.optim.Adam(
                      [self.light_dc], lr=float(_os.environ.get('GS_LIGHT_LR', '0.02')))
                  self._gs = gs
                  from emitters import gs_env_op as _gsop
                  self._gsop = _gsop
                  _lout = _os.environ.get('GS_LIGHT_OUT',
                                          'D:/projPaperNew/results/teapot_gs_light_fit.pt')
                  _ck0 = ck
                  def _save_light_dc(_gs=gs, _ck=_ck0, _out=_lout):
                      try:
                          _o = dict(_ck)
                          _o['sh'] = _gs.sh.detach().cpu().clone()
                          _torch.save(_o, _out)
                          print(f'[light-fit] saved {_out}', flush=True)
                      except Exception as _e:
                          print(f'[light-fit] save failed: {_e}', flush=True)
                  import atexit as _atexit
                  _atexit.register(_save_light_dc)
                  CONSOLE.log(f'GS light fit: {len(gs)} Gaussians, per-Gaussian DC, '
                              f'lr {self.light_opt.param_groups[0]["lr"]}, save {_lout}')
              elif _os.environ.get('GS_TRAIN_LIGHT', '0') == '1' and n_far is not None:
                  _C0 = 0.28209479177387814
                  gs.sh.requires_grad_(True)
                  # global per-channel log-gain on the lamp radiance: rad =
                  # rad0 * exp(gain).  A per-Gaussian DC step was tried first
                  # and is ill-scaled (the 86 bins span 0.1..700, so one Adam
                  # step moves the dim bins by ~50%); the gain keeps the
                  # relative correction uniform and directly tests the light's
                  # brightness/colour participating in the fit.
                  _rows = (int(n_far), int(n_far + n_near))
                  if _rows[1] <= _rows[0]:
                      # shell-only environment (no near lamp): the whole GS
                      # environment is the light, so the gain covers all rows
                      _rows = (0, len(gs))
                  _rad0 = (0.5 + _C0 * gs.sh[_rows[0]:_rows[1], 0, :].detach()).clone()
                  self.light_rows = _rows
                  self.light_C0 = _C0
                  self.light_rad0 = _rad0
                  self.light_gain = _torch.nn.Parameter(
                      _torch.zeros(3, dtype=_rad0.dtype, device=_rad0.device))
                  self.light_opt = _torch.optim.Adam(
                      [self.light_gain],
                      lr=float(_os.environ.get('GS_LIGHT_LR', '0.02')))
                  self._gs = gs
                  with _torch.no_grad():
                      _rad = self.light_rad0 * _torch.exp(self.light_gain.detach())
                      gs.sh[_rows[0]:_rows[1], 0, :] = (_rad - 0.5) / _C0
                  from emitters import gs_env_op as _gsop
                  self._gsop = _gsop
                  _lout = _os.environ.get('GS_LIGHT_OUT',
                                          'D:/projPaperNew/results/head_env_trained.pt')
                  _ck0 = ck

                  def _save_light(_gs=gs, _ck=_ck0, _out=_lout):
                      try:
                          _o = dict(_ck)
                          _o['sh'] = _gs.sh.detach().cpu().clone()
                          _torch.save(_o, _out)
                          print(f'[light] saved {_out}', flush=True)
                      except Exception as _e:
                          print(f'[light] save failed: {_e}', flush=True)

                  import atexit as _atexit
                  _atexit.register(_save_light)
                  CONSOLE.log(
                      f'GS trainable light: rows {_rows[0]}:{_rows[1]} '
                      f'({n_near} Gaussians, DC, global per-channel gain), '
                      f'lr {self.light_opt.param_groups[0]["lr"]}, '
                      f'gain {[round(float(x), 4) for x in self.light_gain.detach()]}, '
                      f'save {_lout}')

        # Set initial rendering resolution
        for sensor in self.opt_config.sensors:
            set_sensor_res(sensor, self.opt_config.init_res)

        if self.config.load_voxel_path is not None:
            self.load_voxels(self.config.load_voxel_path)

        self.curvature_integrator = mi.load_file(
            f'{ASSET_PATH}/common.xml',
            integrator='sdf_curvature',
            parallel=self.mi_config.use_parallel_loading,
            curvature_epsilon=self.config.curvature_epsilon,
        ).integrator()
        self.curvature_integrator.sdf = self.sdf_object

        self.depth_integrator = mi.load_file(
            f'{ASSET_PATH}/common.xml',
            integrator='sdf_normal_depth',
            parallel=self.mi_config.use_parallel_loading,
            curvature_epsilon=self.config.curvature_epsilon,
        ).integrator()
        self.depth_integrator.sdf = self.sdf_object

        # torch.cuda.set_per_process_memory_fraction(0.8, self.device)

    def load_voxels(self, load_voxel_path, adaptive_resolution=True):
        for variable in self.opt_config.variables:
            if isinstance(variable, VolumeVariable):
                var_path = variable.get_variable_path(str(load_voxel_path), suffix='')
                if not pathlib.Path(var_path).exists():
                    CONSOLE.log(f'Cannot find load voxel path {var_path}')
                else:
                    data = np.array(mi.VolumeGrid(var_path))
                    variable.load_data(self.opt, data, adaptive_resolution)
        self.params.update(self.opt_config.get_param_dict(self.opt))

    def mi_step(self, step):
        return step - self.config.takeover_step

    def primal_target_size(self):
        film = self.datamanager.mi_train_sensor_generator.film
        spp = self.mi_config.spp * self.mi_config.primal_spp_mult
        return self.get_target_size(film, spp)

    def backward_target_size(self, half=False, spp=None):
        if spp is None:
            spp = self.mi_config.spp
        film = self.datamanager.mi_train_sensor_generator.film
        # if half:
        #     spp //= 2
        return self.get_target_size(film, spp)

    @staticmethod
    def get_target_size(film, spp):
        film_size = film.crop_size()
        if film.sample_border():
            film_size += 2 * film.rfilter().border_size()
        return int(dr.prod(film_size) * spp)

    def rescale_train_dataset(self, step):
        i = self.mi_step(step)
        if i < 0:
            return
        if i == 0 or self.opt_config.render_upsample_iter is None:
            target_res = self.opt_config.init_res
        else:
            def count_items_not_greater(items, query):
                return sum(item <= query for item in items)

            target_res = self.opt_config.init_res * \
                         2 ** count_items_not_greater(self.opt_config.render_upsample_iter, i)
        mi_train_dataparser_outputs = self.datamanager.mi_train_dataparser_outputs
        original_width = int(mi_train_dataparser_outputs.cameras[0].width)
        target_scale = target_res[0] / original_width
        got_mask = self.config.use_internal_mask and mi_train_dataparser_outputs.mask_filenames is None
        got_occlusion = self.config.use_occlusion_image and (
                mi_train_dataparser_outputs.metadata.get('occlusion_filenames', None) is None or
                mi_train_dataparser_outputs.metadata.get('background_filenames', None) is None)
        if target_scale != self.datamanager.mi_train_dataset.scale_factor or got_mask or got_occlusion:
            if getattr(self, 'trainer', None) is not None:
                if self.config.use_internal_mask:
                    mi_train_dataparser_outputs.mask_filenames = [
                        self.trainer.base_dir / 'internal_masks' / f'{x.stem}.png'
                        for x in mi_train_dataparser_outputs.image_filenames
                    ]
                if self.config.use_occlusion_image:
                    occlusion_load_dir = self.config.occlusion_load_dir
                    if occlusion_load_dir is None:
                        occlusion_load_dir = self.trainer.base_dir
                    mi_train_dataparser_outputs.metadata['occlusion_filenames'] = [
                        occlusion_load_dir / 'occlusion_images' / f'{x.stem}.exr'
                        for x in mi_train_dataparser_outputs.image_filenames
                    ]
                    mi_train_dataparser_outputs.metadata['background_filenames'] = [
                        occlusion_load_dir / 'background_images' / f'{x.stem}.exr'
                        for x in mi_train_dataparser_outputs.image_filenames
                    ]
            self.datamanager.rescale_train(target_scale)
        if target_res[0] >= 512:
            # self.mi_config.primal_spp_mult = self.config.primal_spp_mult // 2
            self.mi_config.spp = self.config.spp // 2
        else:
            # self.mi_config.primal_spp_mult = self.config.primal_spp_mult
            self.mi_config.spp = self.config.spp

    def load_occlusion(self, base_dir):
        mi_train_dataparser_outputs = self.datamanager.mi_train_dataparser_outputs
        target_scale = 1.0
        got_occlusion = self.config.use_occlusion_image and (
                mi_train_dataparser_outputs.metadata.get('occlusion_filenames', None) is None or
                mi_train_dataparser_outputs.metadata.get('background_filenames', None) is None)
        if got_occlusion:
            occlusion_load_dir = self.config.occlusion_load_dir
            if occlusion_load_dir is None:
                occlusion_load_dir = base_dir
            mi_train_dataparser_outputs.metadata['occlusion_filenames'] = [
                occlusion_load_dir / 'occlusion_images' / f'{x.stem}.exr'
                for x in mi_train_dataparser_outputs.image_filenames
            ]
            mi_train_dataparser_outputs.metadata['background_filenames'] = [
                occlusion_load_dir / 'background_images' / f'{x.stem}.exr'
                for x in mi_train_dataparser_outputs.image_filenames
            ]
            self.datamanager.rescale_train(target_scale)

    @check_main_thread
    def load_mean_parameters(self):
        self.opt_config.load_mean_parameters(self.opt)
        self.params.update(self.opt_config.get_param_dict(self.opt))

    @profiler.time_function
    @check_main_thread
    def build_emitter_proposal(self):
        self.path_guiding.build_emitter_proposal(self)
        if os.environ.get('GS_NEAR_MIS') == '1':
            # §4.75: near-lamp MIS arm, enabled once the guiding clusters exist.
            self.sdf_scene.environment().enable_near_mis()
        if getattr(self, 'trainer', None) is not None:
            self.output_emitter_proposal(self.trainer.base_dir / 'emitter_proposal')

    @check_main_thread
    def output_emitter_proposal(self, output_filename):
        self.path_guiding.output_emitter_proposal(output_filename)

    @check_main_thread
    def tsdf_init(self, cameras, depth_images):
        aabb = torch.tensor([
            [0, 0, 0],
            [1, 1, 1],
        ], dtype=torch.float32)
        volume_dims = torch.tensor([self.config.tsdf_res for _ in range(3)])
        tsdf = TSDF.from_aabb(aabb, volume_dims=volume_dims)
        tsdf.to(self.device)
        # camera extrinsics and intrinsics
        c2w: Float[Tensor, "N 4 4"] = to4x4(cameras.camera_to_worlds).to(self.device)
        if self.rotater is not None:
            c2w = self.rotater.apply_c2w_homo(c2w, torch.arange(len(cameras), device=c2w.device).unsqueeze(-1))
        K: Float[Tensor, "N 3 3"] = cameras.get_intrinsics_matrices().to(self.device)
        # Transform SDF to the Mitsuba coordinate space
        c2w = torch_scale_shifted_gl2mi(self.torch_gl2mi_left @ c2w, self.scene_scale)
        depth_images = depth_images.permute(0, 3, 1, 2) / self.scene_scale * 0.5  # shape (N, 1, H, W)

        CONSOLE.print("Integrating the TSDF")
        batch_size = self.config.tsdf_batch_size
        for i in range(0, len(c2w), batch_size):
            tsdf.integrate_tsdf(
                c2w[i: i + batch_size],
                K[i: i + batch_size],
                depth_images[i: i + batch_size],
            )

        CONSOLE.print("Computing Mesh")
        mesh = tsdf.get_mesh()
        CONSOLE.print("Saving TSDF Mesh")
        tsdf.export_mesh(mesh, filename=str(self.trainer.base_dir / "tsdf_mesh.ply"))
        # PyTorch's XYZ order to DrJit's ZYX order
        sdf = atleast_4d(mi.TensorXf(redistancing.redistance(tsdf.values.permute(2, 1, 0) / self.config.tsdf_res)))
        save_voxel_path = self.config.save_voxel_path
        if self.config.save_voxel_inplace:
            save_voxel_path = self.trainer.base_dir / 'tsdf_voxel'
        if save_voxel_path is not None:
            save_voxel_path.mkdir(parents=True, exist_ok=True)
            mi.VolumeGrid(np.array(sdf)).write(
                self.opt_config.variables[0].get_variable_path(str(save_voxel_path), suffix=''))
        self.opt_config.variables[0].load_data(self.opt, sdf)
        self.params.update(self.opt_config.get_param_dict(self.opt))
        torch.cuda.empty_cache()

    def render_internal_mask(self):
        if comms.is_main_process():
            CONSOLE.print(f'[bold yellow]Render internal masks[/bold yellow]')
        if self.datamanager.mi_train_dataset.scale_factor != 1.0:
            self.datamanager.rescale_train(1.0)
        cameras = self.datamanager.mi_train_dataset.cameras
        indices = indices_by_rank(len(cameras))
        depth_images = render_trajectory_video(
            pipeline=self,
            cameras=cameras,
            output_filename=self.trainer.base_dir / 'internal_masks',
            rendered_output_names=['accumulation'],
            return_output_names=['depth', 'accumulation'],
            crop_data=CropData(
                scale=torch.full(size=(3,), fill_value=self.scene_scale * 2, dtype=torch.float32),
            ),
            output_format='images',
            image_format='mask_png',
            colormap_options=ColormapOptions(is_mask=True),
            image_names=[x.stem for x in self.datamanager.mi_train_dataparser_outputs.image_filenames],
            main_process_only=False,
            quiet=True,
            target_device=self.device,
            camera_indices=indices,
        )
        torch.cuda.empty_cache()
        if self.config.use_tsdf_init:
            accumulation_images = torch.stack([depth_images[i] for i in range(1, len(depth_images), 2)], dim=0)
            depth_images = torch.stack([depth_images[i] for i in range(0, len(depth_images), 2)], dim=0)
            depth_images[accumulation_images < 0.5] = 1000.
            if comms.get_world_size() > 1:
                depth_images = pad_gather(depth_images, len(cameras), dim=0)
            self.tsdf_init(cameras, depth_images)
        if comms.get_world_size() > 1:
            comms.synchronize()
        if comms.is_main_process():
            CONSOLE.print(f'[bold green]Done internal masks[/bold green]')

    def render_occlusion(self, output_dirname: str, crop_mode: CropMode, cameras=None):
        if comms.is_main_process():
            CONSOLE.print(f'[bold yellow]Render occlusion images {output_dirname} [/bold yellow]')
        if self.datamanager.mi_train_dataset.scale_factor != 1.0:
            self.datamanager.rescale_train(1.0)
        if cameras is None:
            cameras = self.datamanager.mi_train_dataset.cameras
            base_dir = self.trainer.base_dir
            image_names = [x.stem for x in self.datamanager.mi_train_dataparser_outputs.image_filenames]
        else:
            base_dir = pathlib.Path('')
            image_names = None
        indices = indices_by_rank(len(cameras))
        render_trajectory_video(
            pipeline=self,
            cameras=cameras,
            output_filename=base_dir / output_dirname,
            rendered_output_names=['rgb', 'accumulation'],
            crop_data=CropData(
                scale=torch.full(size=(3,), fill_value=self.scene_scale * 2, dtype=torch.float32),
                crop_mode=crop_mode,
            ),
            output_format='images',
            image_format='exr',
            colormap_options=ColormapOptions(is_mask=True),
            image_names=image_names,
            main_process_only=False,
            quiet=True,
            target_device=self.device,
            camera_indices=indices,
            stack_dim='channel',
        )
        torch.cuda.empty_cache()
        if comms.get_world_size() > 1:
            comms.synchronize()
        if comms.is_main_process():
            CONSOLE.print(f'[bold green]Done occlusion images {output_dirname} [/bold green]')

    def get_training_callbacks(
            self, training_callback_attributes: TrainingCallbackAttributes
    ) -> List[TrainingCallback]:
        callbacks = super().get_training_callbacks(training_callback_attributes)

        def check_no_train(step):
            if step >= self.config.takeover_step and self.trainer.optimizers.schedulers is not None:
                self.no_train()

        if self.config.no_update_nerf:
            callbacks.append(
                TrainingCallback(
                    where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                    update_every_num_iters=1,
                    func=check_no_train,
                )
            )

        def check_internal_mask(step):
            if step == self.config.takeover_step:
                self.render_internal_mask()

        if self.config.render_internal_mask:
            callbacks.append(
                TrainingCallback(
                    where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                    update_every_num_iters=1,
                    func=check_internal_mask,
                )
            )

        def check_render_occlusion(step):
            if step == self.config.takeover_step:
                self.render_occlusion('occlusion_images', CropMode.NEAR2INF)
                self.render_occlusion('background_images', CropMode.FAR)

        if self.config.render_occlusion:
            callbacks.append(
                TrainingCallback(
                    where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                    update_every_num_iters=1,
                    func=check_render_occlusion,
                )
            )

        def check_override_trainer_config(step):
            if self.config.override_trainer_config and self.trainer is not None and step >= self.config.takeover_step:
                GLOBAL_BUFFER["steps_per_log"] = self.trainer.config.logging.steps_per_log = 1
                self.trainer.config.steps_per_eval_batch = 5
                self.trainer.config.steps_per_save = 10

        callbacks.append(
            TrainingCallback(
                where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                update_every_num_iters=1,
                func=check_override_trainer_config,
            )
        )

        def check_rescale(step):
            self.rescale_train_dataset(step)

        callbacks.append(
            TrainingCallback(
                where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                update_every_num_iters=1,
                func=check_rescale,
            )
        )

        def check_build_proposal(step):  # first rescale, then build proposal
            self._step = step
            if self.should_build_emitter_proposal():
                self.build_emitter_proposal()

        callbacks.append(
            TrainingCallback(
                where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                update_every_num_iters=1,
                func=check_build_proposal,
            )
        )

        def check_load_mean(step):
            if step == self.config.load_mean_step:
                self.load_mean_parameters()

        callbacks.append(
            TrainingCallback(
                where_to_run=[TrainingCallbackLocation.AFTER_TRAIN_ITERATION],
                update_every_num_iters=1,
                func=check_load_mean,
            )
        )

        if self.config.render_side_each_iter:
            side_sensors = mi.load_file('differentiable-sdf-rendering/assets/sensors/side.xml').sensors()
            side_sensor_idx = 0
            if comms.is_main_process():
                visualize_output_dir = self.trainer.model_output_dir / '..' / 'visualizations'
                if not visualize_output_dir.exists():
                    visualize_output_dir.mkdir(parents=True, exist_ok=True)

            def render_each_iter(step):
                if step >= self.config.takeover_step:
                    outputs = self.render_camera_outputs(side_sensors, side_sensor_idx)
                    if comms.is_main_process():
                        output_image = outputs['rgb']
                        mi.util.write_bitmap(str(visualize_output_dir / f"{step}.png"),
                                             mi.Bitmap(output_image.cpu().numpy()))

            callbacks.append(
                TrainingCallback(
                    where_to_run=[TrainingCallbackLocation.AFTER_TRAIN_ITERATION],
                    update_every_num_iters=1,
                    func=render_each_iter,
                )
            )

        return callbacks

    def should_build_emitter_proposal(self):
        if self.config.disable_build_emitter_proposal:
            return False
        if not self.training:
            return False
        if self._step < 0:
            return False
        i = self.mi_step(self._step)
        if self.config.no_update_nerf or self.config.emitter_once:
            return i == 0
        else:
            return i >= 0 and i % self.config.steps_per_build_proposal == 0

    def no_train(self):
        for opt in self.trainer.optimizers.optimizers.values():
            for param_group in opt.param_groups:
                param_group['lr'] = 0
                param_group['init_lr'] = 0
        for param_group in self.get_param_groups().values():
            for param in param_group:
                param.requires_grad_(False)
        self.trainer.optimizers.schedulers = {}

    @check_main_thread
    def mi_opt_step(self, step):
        i = self.mi_step(step)
        if not getattr(self, '_lr_logged', False):
            CONSOLE.log(
                f"MI lr: base={self.opt_config.learning_rate} "
                f"texture={getattr(self.opt_config, 'texture_lr', None)} "
                f"adaptive={getattr(self.opt_config, 'adaptive_learning_rate', None)} "
                f"trainer_step={step} mi_step={i}")
            self._lr_logged = True
        if not hasattr(self, '_lr_log_count'):
            self._lr_log_count = 0
        keys = [k for k in self.opt.lr.keys()
                if 'sdf' in k.lower() or 'reflectance' in k.lower()]
        if self._lr_log_count < 2:
            CONSOLE.log(f"lr before step {i}: "
                        + str([(k, float(self.opt.lr[k])) for k in keys]))
        SDFK = 'SamplingIntegrator.sdf.data'
        sdf_b = None
        if self._lr_log_count < 3 and SDFK in self.opt:
            sdf_b = np.array(self.opt[SDFK])
        self.opt_config.validate_gradients(self.opt, i)
        _pin = os.environ.get('SDF_PIN_LR')
        if _pin:
            # §4.80 correction: hold the step-319 endpoint learning rates
            # constant for the ten-step extension, and assert them before
            # every optimiser update (stop at the first mismatch).
            _keymap = {'sdf': 'SamplingIntegrator.sdf.data',
                       'base': 'principled-bsdf.base_color.volume.data',
                       'rough': 'principled-bsdf.roughness.volume.data'}
            _vals = {}
            for _part in _pin.split(','):
                _k, _v = _part.split(':')
                _vals[_keymap[_k.strip()]] = float(_v)
            self.opt.set_learning_rate(_vals)
            for _k, _v in _vals.items():
                _cur = float(self.opt.lr[_k])
                if abs(_cur - _v) > 1e-12 * max(1.0, abs(_v)):
                    raise RuntimeError(f"SDF_PIN_LR mismatch at mi step {i}: {_k} {_cur} != {_v}")
            if os.environ.get('SDF_PIN_LOG', '1') == '1':
                print("[pinlr] mi_step %d spp_per_batch=%s lrs=%s" % (
                    i, getattr(self.config, 'spp_per_batch', None),
                    [(k.split('.')[0], float(self.opt.lr[k])) for k in _vals]), flush=True)
        if os.environ.get('PAIR_DUMP_INIT', '0') == '1' and i == 0:
            # Diagnostic: dump the tensors and the lr actually used by the
            # first opt.step() (i.e. the common init before any update).
            dump_dir = os.environ.get('PAIR_DUMP_DIR', 'outputs/pair_init')
            os.makedirs(dump_dir, exist_ok=True)
            for _k in ('SamplingIntegrator.sdf.data',
                       'diffuse-bsdf.reflectance.volume.data'):
                if _k in self.opt:
                    np.save(os.path.join(dump_dir, _k.replace('.', '_') + '.npy'),
                            np.array(self.opt[_k]))
            CONSOLE.log(
                "PAIR_DUMP_INIT: pre-step tensors written to " + dump_dir + "; lr="
                + str([(k, float(self.opt.lr[k])) for k in self.opt.lr.keys()
                       if 'sdf' in k.lower() or 'reflectance' in k.lower()]))
        if os.environ.get('MI_FREEZE_OBJECT', '0') != '1':
            self.opt.step()
        sdf_s = np.array(self.opt[SDFK]) if sdf_b is not None else None
        upsampled = self.opt_config.validate_params(self.opt, i)
        anneal_steps = int(os.environ.get('PAIR_ANNEAL_STEPS', '0') or 0)
        if anneal_steps > 0:
            # Paired-reconstruction protocol: cosine-anneal the Mitsuba SDF and
            # albedo learning rates from the step-0 effective value down to
            # PAIR_ANNEAL_FINAL (default 0) over `anneal_steps` iterations.
            # Opt-in only; with the variable unset the training path is unchanged.
            import math as _math
            lr_keys = [k for k in self.opt.lr.keys()
                       if 'sdf' in k.lower() or 'reflectance' in k.lower()
                       or 'base_color' in k.lower()]
            if not hasattr(self, '_anneal_lr0'):
                self._anneal_lr0 = {k: float(self.opt.lr[k]) for k in lr_keys}
                CONSOLE.log(f"lr anneal: base={self._anneal_lr0} "
                            f"steps={anneal_steps} "
                            f"final={os.environ.get('PAIR_ANNEAL_FINAL', '0')}")
            final_lr = float(os.environ.get('PAIR_ANNEAL_FINAL', '0') or 0)
            t = min((i + 1) / anneal_steps, 1.0)
            frac = 0.5 * (1.0 + _math.cos(_math.pi * t))
            lrs = {k: final_lr + (self._anneal_lr0[k] - final_lr) * frac
                   for k in lr_keys}
            self.opt.set_learning_rate(lrs)
            if os.environ.get('PAIR_LOG_LR', '0') == '1':
                CONSOLE.log(f"lr step {i}: "
                            + str([(k, float(v)) for k, v in lrs.items()]))
        if self._lr_log_count < 2:
            CONSOLE.log(f"lr after validate step {i}: "
                        + str([(k, float(self.opt.lr[k])) for k in keys]))
            self._lr_log_count += 1
        if sdf_b is not None:
            sdf_v = np.array(self.opt[SDFK])
            if sdf_b.shape != sdf_v.shape:
                CONSOLE.log(f"SDF step {i}: grid {sdf_b.shape} -> {sdf_v.shape} "
                            f"(adaptive upsample; change stats skipped)")
            else:
                zero = np.abs(sdf_b) < 0.01

                def stat(a, b):
                    dd = np.abs(a - b)
                    return (float(dd.mean()),
                            float(dd[zero].mean()) if zero.any() else 0.0,
                            float(dd.max()))

                CONSOLE.log(
                    f"SDF step {i}: opt.step mean/zero/max={stat(sdf_b, sdf_s)}, "
                    f"validate={stat(sdf_s, sdf_v)}, total={stat(sdf_b, sdf_v)}, "
                    f"zero_voxels={int(zero.sum())}")
        if upsampled:
            clear_memory()
        self.opt_config.update_scene(self.sdf_scene, i)
        self.params.update(self.opt_config.get_param_dict(self.opt))

    def state_dict(self, *args, destination=None, prefix='', keep_vars=False):
        if destination is None:
            destination = OrderedDict()
            destination._metadata = OrderedDict()

        if comms.is_main_process():
            for var in self.opt_config.variables:
                param = var.export(self.opt).torch()
                destination[prefix + var.k] = param if keep_vars else param.detach()

            self.path_guiding.state_dict(*args, destination=destination, prefix=prefix, keep_vars=keep_vars)

        super().state_dict(destination=destination, prefix=prefix, keep_vars=keep_vars)
        return destination

    def load_pipeline(self, loaded_state: Dict[str, Any], step: int) -> None:
        if comms.is_main_process():
            import os as _os
            reset_init = _os.environ.get('PAIRED_RESET_INIT', '0') == '1'
            for var in self.opt_config.variables:
                if reset_init and (var.k.endswith('sdf.data')
                                   or var.k.endswith('reflectance.volume.data')
                                   or var.k.endswith('base_color.volume.data')):
                    # paired reconstruction: keep the common initial SDF and
                    # albedo, load only the environment (NeRF/vMF) parameters
                    if var.k in loaded_state:
                        del loaded_state[var.k]
                    continue
                mi_value = None
                if var.k.endswith('sdf.data') and self.config.sdf_cube_size is not None:
                    mi_value = mi_create_cube_sdf(dr.shape(self.opt[var.k]), self.config.sdf_cube_size)
                elif (var.k.endswith('reflectance.volume.data') or var.k.endswith(
                        'base_color.volume.data')) and self.config.albedo_override is not None:
                    mi_value = dr.empty(mi.TensorXf, dr.shape(self.opt[var.k]))
                    for i in range(len(self.config.albedo_override)):
                        mi_value[..., i] = self.config.albedo_override[i]
                elif var.k.endswith('roughness.volume.data') and self.config.roughness_override is not None:
                    mi_value = dr.full(mi.TensorXf, self.config.roughness_override, dr.shape(self.opt[var.k]))
                elif var.k in loaded_state:
                    mi_value = torch_to_drjit(loaded_state[var.k].to(self.device))
                if var.k in loaded_state:
                    del loaded_state[var.k]
                if mi_value is not None:
                    var.load(self.opt, mi_value, self.mi_step(step))

            self.params.update(self.opt_config.get_param_dict(self.opt))

            self.path_guiding.load_pipeline(loaded_state, step)
            if os.environ.get('GS_NEAR_MIS') == '1':
                # §4.75: the guiding params are loaded from the checkpoint at
                # eval time (no proposal rebuild); enable near MIS here.
                self.sdf_scene.environment().enable_near_mis()

        super().load_pipeline(loaded_state, step)

    def handle_get_rgb(self, target_size: int):
        recv_payload = pad_scatter((target_size, 6), self.device, 0)
        o, v = torch.split(recv_payload, [3, 3], dim=-1)
        camera_idx = scatter_camera_idx()
        ray_bundle = get_ray_bundle(o, v, self.torch_mi2gl_left, self.scene_scale, camera_idx, self.rotater)
        rgb = self.model.get_rgb_for_camera_ray_bundle(ray_bundle)
        pad_gather(rgb, target_size, 0)
        # outputs = self.model.get_point_lights_for_camera_ray_bundle(ray_bundle)
        # rgb, depth = outputs['rgb'], outputs['depth']
        # payload = torch.cat([rgb, depth], dim=-1)
        # pad_gather(payload, target_size, 0)

    def handle_backward(self, target_size: int):
        recv_payload = pad_scatter((target_size, 9), self.device, 0)
        o, v, grad_out = torch.split(recv_payload, [3, 3, 3], dim=-1)
        o.requires_grad = True
        v.requires_grad = True
        camera_idx = scatter_camera_idx()
        ray_bundle = get_ray_bundle(o, v, self.torch_mi2gl_left, self.scene_scale, camera_idx, self.rotater)
        self.backward_for_camera_ray_bundle(ray_bundle, grad_out)
        grad = torch.cat([o.grad, v.grad], dim=-1)
        pad_gather(grad, target_size, 0)

    def handle_forward(self, target_size: int):
        recv_payload = pad_scatter((target_size, 12), self.device, 0)
        o, v, grad_o, grad_v = torch.split(recv_payload, [3, 3, 3, 3], dim=-1)
        with forward_ad.dual_level():
            o = forward_ad.make_dual(o, grad_o)
            v = forward_ad.make_dual(v, grad_v)
            camera_idx = scatter_camera_idx()
            ray_bundle = get_ray_bundle(o, v, self.torch_mi2gl_left, self.scene_scale, camera_idx, self.rotater)
            ray_bundle.origins, grad_o = forward_ad.unpack_dual(ray_bundle.origins)
            ray_bundle.directions, grad_v = forward_ad.unpack_dual(ray_bundle.directions)
        grad_rgb = self.model.forward_grad_for_camera_ray_bundle(ray_bundle, grad_o, grad_v)
        pad_gather(grad_rgb, target_size, 0)

    @profiler.time_function
    def get_train_loss_dict(self, step: int, model_output_dir: pathlib.Path | None = None):
        if not self.takeover_backward(step):
            return super().get_train_loss_dict(step)
        loss_dict = {}
        # ALB_SRGB=1: in the final resolution stage, drive the base-colour
        # parameters with an sRGB squared error on the training foreground
        # while every other parameter keeps the configured image loss.  The
        # base-colour gradient is matched once to the original loss gradient
        # norm at the first active update and then held fixed.
        _alb_srgb = (os.environ.get('ALB_SRGB', '0') == '1'
                     and self.mi_step(step) >= int(os.environ.get('ALB_SRGB_START', '255')))
        _alb_keys = [k.strip() for k in os.environ.get(
            'ALB_SRGB_KEYS', 'principled-bsdf.base_color.volume.data').split(',') if k.strip()]
        if not hasattr(self, '_alb_srgb_scale'):
            self._alb_srgb_scale = None
        model_outputs = []
        import time as _time
        _t_start = _time.time()
        _t_render = 0.0
        _t_bwd = 0.0
        _qstat0 = None
        try:
            import emitters.vMF as _vmf_mod
            _qstat0 = (int(_vmf_mod.GS_EVAL_STATS['calls']),
                       int(_vmf_mod.GS_EVAL_STATS['N']),
                       int(_vmf_mod.GS_EVAL_STATS['active']))
        except Exception:
            _qstat0 = None
        # PAIR_PROFILE=1: torch profiler around the whole step (CPU + CUDA),
        # so the query's wall and device time, the sort, the 16-step gather
        # loop, allocation and synchronisation are measured in the same run.
        _prof = None
        if (os.environ.get('PAIR_PROFILE', '0') == '1'
                and self.mi_step(step) >= int(os.environ.get('PAIR_PROFILE_SKIP', '0'))):
            _acts = ([torch.profiler.ProfilerActivity.CUDA]
                     if os.environ.get('PAIR_PROFILE_CUDA_ONLY', '0') == '1'
                     else [torch.profiler.ProfilerActivity.CPU,
                           torch.profiler.ProfilerActivity.CUDA])
            _prof = torch.profiler.profile(activities=_acts, profile_memory=False,
                                           record_shapes=False)
            _prof.start()
        if getattr(self, 'light_opt', None) is not None:
            if getattr(self, 'light_mode', 'gain') == 'dc':
                with torch.no_grad():
                    _r = self.light_r0 * torch.exp(self.light_dc)
                    self._gs.sh[self.light_rows[0]:self.light_rows[1], 0, :] = (
                        _r - 0.5) / self.light_C0
            else:
                with torch.no_grad():
                    _rad = self.light_rad0 * torch.exp(self.light_gain.detach())
                    self._gs.sh[self.light_rows[0]:self.light_rows[1], 0, :] = (
                        _rad - 0.5) / self.light_C0
        _diag_steps = [int(x) for x in
                       os.environ.get('PAIR_GRAD_DIAG_STEPS', '0').split(',')
                       if x.strip()]
        _diag_dir = None
        if (os.environ.get('PAIR_GRAD_DIAG', '0') == '1'
                and self.mi_step(step) in _diag_steps):
            _diag_dir = os.path.join(
                os.environ.get('PAIR_GRAD_DIAG_DIR', 'outputs/grad_diag'),
                f'step{self.mi_step(step)}')
            os.makedirs(_diag_dir, exist_ok=True)
        self.model.clear_other_losses()
        self.set_ddp_period()
        with disable_aabb(self.model):
            if comms.is_main_process():
                self.path_guiding.set_training_period(self.opt_config.batch_size * (self.mi_config.primal_spp_mult + 1),
                                                      self.opt_config.batch_size)
                for i in range(self.opt_config.batch_size):
                    sensor, batch = self.datamanager.next_train_mitsuba(step)
                    img_index = int(batch['image_idx'])
                    if self.rotater is not None:
                        if comms.is_main_process():
                            self.rotater.apply_sdf_scene(self.sdf_scene, img_index)
                        self.rotater.apply_mi_sensor(sensor, img_index)
                    model_output = {
                        'rgb': 0,
                        'mask': 0,
                        'index': img_index,
                    }
                    seed = (self.seed + img_index * self.mi_config.primal_spp_mult
                            + int(os.environ.get('PAIR_SEED_OFFSET', '0') or 0))
                    seed_grad = self.seed + (
                            img_index + len(self.datamanager.mi_train_dataset)) * self.mi_config.primal_spp_mult
                    _avg_spp = int(os.environ.get('PAIR_AVG_PRED_SPP', '0') or 0)
                    _avg_k = int(os.environ.get('PAIR_AVG_PRED_K', '0') or 0)
                    _rt = _time.time()
                    if _avg_spp > 1:
                        # one render with N spp: the film returns the mean over
                        # N samples, the same estimator as the K-render average
                        # but in a single, better-saturated wavefront
                        img = render_aggregate(
                            self.sdf_scene,
                            spp=_avg_spp, spp_per_batch=_avg_spp,
                            seed=seed, seed_grad=seed_grad,
                            params=self.params, sensor=sensor,
                            power_of_two=self.config.power_of_two,
                        )
                        img, mask = img[..., :3], img[..., 3]
                    elif _avg_k > 1:
                        # differentiable K-sample prediction average: the loss
                        # is evaluated on mean_s p_s, not on each p_s; this is
                        # grad_rho l(mean p_s) (§2.46)
                        _imgs, _masks = [], []
                        for _k in range(_avg_k):
                            _ik = render_aggregate(
                                self.sdf_scene,
                                spp=self.mi_config.spp * self.mi_config.primal_spp_mult,
                                spp_per_batch=self.mi_config.spp,
                                seed=seed + _k,
                                seed_grad=seed_grad + _k,
                                params=self.params, sensor=sensor,
                                power_of_two=self.config.power_of_two,
                            )
                            _imgs.append(_ik[..., :3])
                            _masks.append(_ik[..., 3])
                        img = sum(_imgs) / _avg_k
                        mask = sum(_masks) / _avg_k
                    else:
                        img = render_aggregate(
                            self.sdf_scene,
                            spp=self.mi_config.spp * self.mi_config.primal_spp_mult,
                            spp_per_batch=self.mi_config.spp,
                            seed=seed,
                            seed_grad=seed_grad,
                            params=self.params, sensor=sensor,
                            power_of_two=self.config.power_of_two,
                        )
                        img, mask = img[..., :3], img[..., 3]
                    if self.config.use_occlusion_image:
                        occlusion = mi.TensorXf(batch['occlusion'].float().to(self.device))
                        occlusion_mask = mi.TensorXf(batch['occlusion_mask'].float().to(self.device))
                        background = mi.TensorXf(batch['background'].float().to(self.device))
                        img = img + (1 - mask[..., None]) * background
                        img = occlusion + (1 - occlusion_mask) * img
                    model_output['rgb'] += img
                    model_output['mask'] += mask
                    self.seed += len(self.datamanager.mi_train_dataset) * self.mi_config.primal_spp_mult * 2
                    ref_img = mi.TensorXf(batch['image'].reshape(img.shape).float().to(self.device))
                    _mask_mode = os.environ.get('PAIR_GRAD_MASK', '')
                    _loss_fn = (losses.l1
                                if os.environ.get('PAIR_IMAGE_LOSS', '') == 'l1'
                                else self.opt_config.loss)
                    if _mask_mode in ('tail', 'rest', 'file'):
                        # split the relative-L1 loss into the severely
                        # under-estimated samples (pred < obs/2) and the rest,
                        # for the tail-contribution check; the two weights sum
                        # to one, so their gradients must add to the full one.
                        # 'file' loads a fixed pixel mask per image index.
                        if _mask_mode == 'file':
                            _mdir = os.environ.get('PAIR_GRAD_MASK_DIR', '')
                            _mp = os.path.join(_mdir, f'{img_index}.npy')
                            if _mdir and os.path.exists(_mp):
                                _w = mi.TensorXf(np.load(_mp).astype(np.float32))
                            else:
                                _w = mi.TensorXf(np.zeros(
                                    tuple(np.asarray(img).shape), np.float32))
                        else:
                            _tail = img < 0.5 * ref_img
                            _w = dr.select(_tail, 1.0, 0.0) if _mask_mode == 'tail' \
                                else dr.select(_tail, 0.0, 1.0)
                        view_loss = (self.config.view_loss_mult *
                                     _loss_fn(img, ref_img, weight=_w)
                                     / self.opt_config.batch_size)
                    else:
                        view_loss = (self.config.view_loss_mult *
                                     _loss_fn(img, ref_img) / self.opt_config.batch_size)
                    loss_dict['view_loss'] = loss_dict.get('view_loss', 0) + view_loss.torch()
                    render_loss = view_loss
                    if 'mask' in batch:
                        ref_mask = mi.TensorXf(batch['mask'].reshape(mask.shape).float().to(self.device))
                        mask_loss = self.config.mask_loss_mult * \
                                    self.opt_config.mask_loss(mask, ref_mask) / self.opt_config.batch_size
                        loss_dict['mask_loss'] = loss_dict.get('mask_loss', 0) + mask_loss.torch()
                        render_loss += mask_loss
                    _t_render += _time.time() - _rt
                    _bt = _time.time()
                    if (_alb_srgb
                            and any(_k in self.opt for _k in _alb_keys)):
                        _ref_mask = None
                        if 'mask' in batch:
                            _ref_mask = mi.TensorXf(
                                batch['mask'].reshape(mask.shape).float().to(self.device))
                        else:
                            _ref_mask = _read_train_mask(
                                self.datamanager, img_index, img.shape)
                        if _ref_mask is None:
                            _ref_mask = dr.detach(mask)
                        _s = _dr_linear_to_srgb(img)
                        _r = _dr_linear_to_srgb(ref_img)
                        _mse = (dr.sum(_ref_mask * (_s - _r) * (_s - _r))
                                / (3.0 * dr.sum(_ref_mask) + 1e-8))
                        # 1) sRGB loss on the shared graph (keep the graph)
                        dr.backward(_mse, flags=dr.ADFlag.ClearNone)
                        _g_alb = {}
                        for _k in _alb_keys:
                            if _k in self.opt and dr.grad_enabled(self.opt[_k]):
                                _g_alb[_k] = mi.TensorXf(dr.grad(self.opt[_k]))
                        # 2) the configured loss for every other parameter
                        for _k in self.opt.keys():
                            if dr.grad_enabled(self.opt[_k]):
                                dr.set_grad(self.opt[_k], 0.0)
                        dr.backward(render_loss)
                        if self._alb_srgb_scale is None and _g_alb:
                            _num = 0.0
                            for _k in _alb_keys:
                                if _k in self.opt and dr.grad_enabled(self.opt[_k]):
                                    _gk = dr.grad(self.opt[_k])
                                    _num += float(np.array(dr.detach(
                                        dr.sqrt(dr.sum(_gk * _gk)))).ravel()[0])
                            _den = 0.0
                            for _k, _gg in _g_alb.items():
                                _den += float(np.array(dr.detach(
                                    dr.sqrt(dr.sum(_gg * _gg)))).ravel()[0])
                            self._alb_srgb_scale = (_num / _den) if _den > 0 else 1.0
                            CONSOLE.log(f'[albedo-srgb] gradient scale '
                                        f'{self._alb_srgb_scale:.4f} at update '
                                        f'{self.mi_step(step)}')
                        # 3) restore the base-colour gradient (scaled sRGB)
                        for _k, _gg in _g_alb.items():
                            dr.set_grad(self.opt[_k], self._alb_srgb_scale * _gg)
                        loss_dict['albedo_srgb'] = _mse.torch()
                    else:
                        dr.backward(render_loss)
                    _t_bwd += _time.time() - _bt

                    if _diag_dir is not None:
                        np.save(os.path.join(_diag_dir, f'cam{i}_{img_index}_pred.npy'),
                                np.array(img))
                        np.save(os.path.join(_diag_dir, f'cam{i}_{img_index}_obs.npy'),
                                np.array(ref_img))
                        np.save(os.path.join(_diag_dir, f'cam{i}_{img_index}_mask.npy'),
                                np.array(mask))

                    if self.config.curvature_loss_mult > 0:
                        curvature_img = mi.render(
                            self.sdf_scene,
                            spp=self.config.curvature_spp,
                            seed=self.seed + img_index * self.mi_config.primal_spp_mult,
                            seed_grad=self.seed + (
                                    img_index + len(
                                self.datamanager.mi_train_dataset)) * self.mi_config.primal_spp_mult,
                            params=self.params, sensor=sensor,
                            integrator=self.curvature_integrator,
                        )
                        curvature_img, curvature_mask = curvature_img[..., :3], curvature_img[..., 3]
                        curvature_cnt = dr.sum(curvature_mask)
                        curvature_loss = mi.Float(0.)
                        if float(curvature_cnt.torch()) > 0:
                            curvature_loss = self.config.curvature_loss_mult * dr.sum(curvature_img) / curvature_cnt
                        if dr.grad_enabled(curvature_loss):
                            dr.backward(curvature_loss)
                        loss_dict['curvature_loss'] = loss_dict.get('curvature_loss', 0) + curvature_loss.torch()

                    model_outputs.append(model_output)
                    if model_output_dir is not None:
                        if not model_output_dir.exists():
                            model_output_dir.mkdir(parents=True, exist_ok=True)
                        mi.util.write_bitmap(
                            str(model_output_dir / f'{step}-{i}-{img_index}.png'),
                            mi.Bitmap(model_output['rgb'])
                        )
                        if self.config.save_mask:
                            mask_output_dir = model_output_dir.parent / 'mask_outputs'
                            if not mask_output_dir.exists():
                                mask_output_dir.mkdir(parents=True, exist_ok=True)
                            mi.util.write_bitmap(
                                str(mask_output_dir / f'{step}-{i}-{img_index}.png'),
                                mi.Bitmap(model_output['mask'])
                            )
                reg_loss = self.opt_config.eval_regularizer(self.opt, self.sdf_object, step)
                if (dr.grad_enabled(reg_loss)
                        and os.environ.get('PAIR_SKIP_REG', '0') != '1'):
                    dr.backward(reg_loss)
                loss_dict['reg_loss'] = reg_loss.torch()
                if _diag_dir is not None:
                    for _k in ('diffuse-bsdf.reflectance.volume.data',
                               'SamplingIntegrator.sdf.data'):
                        if _k in self.opt and dr.grad_enabled(self.opt[_k]):
                            np.save(os.path.join(
                                _diag_dir, _k.replace('.', '_') + '_grad.npy'),
                                np.array(dr.grad(self.opt[_k])))
                self.opt_config.update_loss_dict(self.opt, loss_dict)
            else:
                for i in range(self.opt_config.batch_size):
                    iter_spps = divide_spp(spp=self.mi_config.spp * self.mi_config.primal_spp_mult,
                                           spp_per_batch=self.mi_config.spp,
                                           power_of_two=self.config.power_of_two)
                    for iter_spp in iter_spps:
                        self.handle_get_rgb(self.backward_target_size(spp=iter_spp))
                    last_spp = iter_spps[-1]
                    self.handle_get_rgb(self.backward_target_size(spp=last_spp))
                    if not self.config.detach_op:
                        self.handle_backward(self.backward_target_size(half=False, spp=last_spp))
        if getattr(self, 'light_opt', None) is not None:
            _buf = self._gsop.LIGHT_GRAD["buf"]
            if _buf is not None and getattr(self, 'light_mode', 'gain') == 'dc':
                _gsh = _buf[self.light_rows[0]:self.light_rows[1], 0, :].clone()
                with torch.no_grad():
                    _r = self.light_r0 * torch.exp(self.light_dc)
                # dL/dg = dL/dsh * dsh/dr * dr/dg = (dL/dsh / C0) * r
                self.light_dc.grad = _gsh / self.light_C0 * _r
                self.light_opt.step()
                self.light_opt.zero_grad(set_to_none=True)
                _buf.zero_()
                with torch.no_grad():
                    _r = self.light_r0 * torch.exp(self.light_dc)
                    self._gs.sh[self.light_rows[0]:self.light_rows[1], 0, :] = (
                        _r - 0.5) / self.light_C0
                _buf = None
            if _buf is not None:
                _g = _buf[self.light_rows[0]:self.light_rows[1], 0, :].clone()
                with torch.no_grad():
                    _rad = self.light_rad0 * torch.exp(self.light_gain.detach())
                # dL/dgain_c = sum_i dL/drad_ic * rad_ic
                self.light_gain.grad = (_g * self.light_C0 * _rad).sum(0)
                self.light_opt.step()
                self.light_opt.zero_grad(set_to_none=True)
                _buf.zero_()
                with torch.no_grad():
                    _rad = self.light_rad0 * torch.exp(self.light_gain.detach())
                    self._gs.sh[self.light_rows[0]:self.light_rows[1], 0, :] = (
                        _rad - 0.5) / self.light_C0
                if os.environ.get('PAIR_TIMING', '0') == '1':
                    CONSOLE.log(
                        f'[light] step {self.mi_step(step)} gain '
                        f'{[round(float(x), 4) for x in self.light_gain.detach()]} '
                        f'(x{[round(float(x), 3) for x in torch.exp(self.light_gain.detach())]})')
        # other nerfacto losses
        loss_dict.update(self.model.other_losses)
        if self.config.no_update_nerf:
            loss_dict.update({'dummy_loss': 0.})
        self.model.clear_other_losses()
        if _prof is not None:
            _prof.stop()
            import json as _json
            try:
                _pdir = os.environ.get('PAIR_PROFILE_DIR',
                                       'outputs/query_profile')
                os.makedirs(_pdir, exist_ok=True)
                _rows = []
                for _e in _prof.key_averages():
                    _rows.append({"key": _e.key, "count": int(_e.count),
                                  "cpu_us": float(getattr(_e, 'self_cpu_time_total', 0.0)),
                                  "cuda_us": float(getattr(_e, 'self_device_time_total', 0.0))})
                _sno = self.mi_step(step)
                _json.dump({"step": int(_sno), "ops": _rows},
                           open(os.path.join(_pdir, f'profile_step{_sno}.json'), 'w'),
                           indent=1)
                self._prof = None
                CONSOLE.log(f"[profile] wrote {_pdir}/profile_step{_sno}.json "
                            f"({len(_rows)} ops)")
            except Exception as _exc:
                CONSOLE.log(f"[profile] export failed: {_exc}")
        if os.environ.get('PAIR_TIMING', '0') == '1':
            _tn = _time.time() - _t_start
            _qs = ""
            if _qstat0 is not None:
                try:
                    _qs = (" q_calls=%d q_rays=%.2fM q_active=%.2fM" % (
                        int(_vmf_mod.GS_EVAL_STATS['calls']) - _qstat0[0],
                        (int(_vmf_mod.GS_EVAL_STATS['N']) - _qstat0[1]) / 1e6,
                        (int(_vmf_mod.GS_EVAL_STATS['active']) - _qstat0[2]) / 1e6))
                except Exception:
                    _qs = ""
            CONSOLE.log(f"[timing] render={_t_render:.2f}s backward={_t_bwd:.2f}s "
                        f"total={_tn:.2f}s peak={torch.cuda.max_memory_allocated()/2**30:.2f}GB"
                        + _qs)

        if model_output_dir is not None and self.config.save_envmap:
            envmap_output_dir = model_output_dir.parent / 'envmap_outputs'
            if not envmap_output_dir.exists():
                envmap_output_dir.mkdir(parents=True, exist_ok=True)
            envmap = mi.Bitmap(self.params[ENV_DEFAULT_KEY][:, :-1])
            mi.util.write_bitmap(str(envmap_output_dir / f'{step}.png'), envmap)
            if (self.trainer is not None and self.config.envmap_last_save_exr and
                    step + 1 == self.trainer.config.max_num_iterations):
                envmap.write(str(envmap_output_dir / f'{step}.exr'))
        return model_outputs, loss_dict, {}

    def render_camera_outputs(self, cameras, camera_idx, crop_data=None):
        if crop_data is not None or self.config.use_nerf_render:  # output masks
            return super().render_camera_outputs(cameras, camera_idx, crop_data)
        sensor = self.get_mi_sensor(cameras, camera_idx, filter_type='box' if self.config.denoise else 'gaussian')
        outputs = {}
        with disable_aabb(self.model):
            if comms.is_main_process():
                with dr.suspend_grad():
                    kwargs = {}
                    if self.config.denoise:
                        kwargs.update({
                            'denoise_no_gbuffer': True,
                        })
                    img = render_aggregate(self.sdf_scene, sensor=sensor,
                                           spp=self.mi_config.spp * self.mi_config.primal_spp_mult,
                                           spp_per_batch=self.config.spp_per_batch,
                                           power_of_two=self.config.power_of_two,
                                           seed=int(os.environ.get('PAIR_EVAL_SEED', '0')),
                                           **kwargs)
                    img, mask = img[..., :3], img[..., 3]
                img = img.torch()
                mask = mask.torch().unsqueeze(-1)
                if self.config.mi_config_name == 'warpemitterdistribution':
                    outputs.update({
                        'primal_importance': img[..., 0:1],
                        'adjoint_0_importance': img[..., 1:2],
                        'adjoint_1_importance': img[..., 2:3],
                        'mask': mask,
                    })
                else:
                    outputs.update({
                        'rgb': img,
                        'mask': mask,
                    })
            else:
                iter_spps = divide_spp(spp=self.mi_config.spp * self.mi_config.primal_spp_mult,
                                       spp_per_batch=self.config.spp_per_batch,
                                       power_of_two=self.config.power_of_two)
                for iter_spp in iter_spps:
                    self.handle_get_rgb(self.get_target_size(sensor.film(), iter_spp))
        return outputs

    def render_forward_gradient(self, cameras, camera_idx, axis, spp, spp_per_batch, target_value):
        sensor = self.get_mi_sensor(cameras, camera_idx)
        outputs = {}
        with disable_aabb(self.model):
            if comms.is_main_process():
                img, grad, _ = eval_forward_gradient(self.sdf_scene, self.mi_config, axis=axis, spp=spp,
                                                     fd_spp=spp, sensor=sensor, spp_per_batch=spp_per_batch,
                                                     target_value=target_value, power_of_two=self.config.power_of_two)
                img, mask = img[..., :3], img[..., 3]
                grad, grad_mask = grad[..., :3], grad[..., 3]
                outputs.update({
                    'rgb': img.torch(),
                    'grad': grad.torch(),
                    'mask': mask.torch().unsqueeze(-1),
                    'grad_mask': grad_mask.torch().unsqueeze(-1),
                })
            else:
                iter_spps = divide_spp(spp, spp_per_batch, power_of_two=self.config.power_of_two)
                for iter_spp in iter_spps:
                    forward_target_size = self.get_target_size(sensor.film(), iter_spp)
                    forward_ad_target_size = self.get_target_size(sensor.film(), iter_spp)
                    if self.mi_config.use_finite_differences:
                        self.handle_get_rgb(forward_target_size)
                        self.handle_get_rgb(forward_target_size)
                    else:
                        self.handle_get_rgb(forward_target_size)
                        self.handle_get_rgb(forward_target_size)
                        if not self.config.detach_op:
                            self.handle_forward(forward_ad_target_size)
        return outputs

    def _rot_index(self, cameras, camera_idx):
        """Map an eval-dataset-local camera index to a train-table index.

        The rotater's rotation table is indexed in train-split order, but the
        render path indexes the eval split locally (0..N-1).  Without this
        mapping every eval frame gets rotation_ids[local_idx], which silently
        renders the object at the wrong rotation for frames with rotation != 0.
        The eval dataparser outputs carry the per-frame rotation values, so we
        resolve the rotation id and use any train index that has it.
        """
        try:
            ed = getattr(self.datamanager, 'eval_dataset', None)
            if ed is not None and self.rotater is not None:
                rots = ed._dataparser_outputs.metadata.get('rotations')
                if rots is not None and 0 <= int(camera_idx) < len(rots):
                    rot_id = self.rotater.id_mapping[rots[int(camera_idx)]]
                    # any train-table index with the right rotation id
                    mapped = int(self.rotater.same_rotations[rot_id][0])
                    if not getattr(self, '_rot_map_logged', False):
                        print(f"[rot-map] local {camera_idx} rot {rots[int(camera_idx)]} "
                              f"-> train idx {mapped}")
                        self._rot_map_logged = True
                    return mapped
        except Exception as exc:
            print(f"[rot-map] fallback for {camera_idx}: {exc}")
        return camera_idx

    def get_mi_sensors(self, cameras, camera_indices, filter_type='gaussian'):
        if isinstance(cameras, list):
            sensors = [cameras[x] for x in camera_indices]
            if self.config.apply_rotation_camera_file:
                for sensor, camera_idx in zip(sensors, camera_indices):
                    # Remember, here we DO apply camera optimizer
                    if self.rotater is not None:
                        self.rotater.apply_mi_sensor(sensor, camera_idx)
                if self.rotater is not None and len(camera_indices) > 0:
                    if comms.is_main_process():
                        self.rotater.apply_sdf_scene(self.sdf_scene, camera_indices[0])
        else:
            mi_sensor_generator = MitsubaSensorGenerator(cameras.to(self.device), self.scene_scale,
                                                         self.datamanager.train_camera_optimizer,
                                                         filter_type=filter_type)
            sensors = []
            for camera_idx in camera_indices:
                sensor = mi_sensor_generator(camera_idx)
                # Remember, here we DO apply camera optimizer
                if self.rotater is not None:
                    self.rotater.apply_mi_sensor(sensor, self._rot_index(cameras, camera_idx))
                sensors.append(sensor)
            if self.rotater is not None and len(camera_indices) > 0:
                if comms.is_main_process():
                    self.rotater.apply_sdf_scene(self.sdf_scene,
                                                 self._rot_index(cameras, camera_indices[0]))
                    # Limitation: assume all selected camera_indices have the same rotation state
        return sensors

    def get_mi_sensor(self, cameras, camera_idx, filter_type='gaussian'):
        return self.get_mi_sensors(cameras, [camera_idx], filter_type=filter_type)[0]

    @profiler.time_function
    def backward_for_camera_ray_bundle(self, camera_ray_bundle: RayBundle, grad_out: torch.Tensor) -> None:
        """Takes in camera parameters and computes the output of the model.

        Args:
            camera_ray_bundle: ray bundle to calculate outputs over
            grad_out: gradients of the output rgb
        """
        # recover random generator states
        for (g, state) in zip(self.model.get_generators(), self.model.generator_states):
            g.set_state(state)
        num_rays_per_chunk = self.model.config.backward_num_rays_per_chunk
        num_rays = len(camera_ray_bundle)
        self.model._num_processed_rays += num_rays
        cpu_or_cuda_str: str = str(self.device).split(":")[0]

        origins = camera_ray_bundle.origins
        camera_ray_bundle.origins = origins.detach()
        camera_ray_bundle.origins.requires_grad = origins.requires_grad
        directions = camera_ray_bundle.directions
        camera_ray_bundle.directions = directions.detach()
        camera_ray_bundle.directions.requires_grad = directions.requires_grad
        dummy_optimizer = torch.optim.Adam([camera_ray_bundle.origins, camera_ray_bundle.directions])

        # Dummy optimizer used to unscale the gradients of the inputs

        def backward_iter(__ray_bundle, __grad_out_chunk):
            with torch.autocast(device_type=cpu_or_cuda_str, enabled=self.model.mixed_precision):
                outputs, reg_loss_dict = self._model(ray_bundle=__ray_bundle, is_backward=True)
                __loss = torch.sum(outputs['rgb'] * __grad_out_chunk)
                for v in reg_loss_dict.values():
                    __loss += torch.sum(v)
                self.model.aggregate_other_losses(reg_loss_dict)
            self.model.grad_scaler.scale(__loss).backward()  # type: ignore

        is_last = self.ddp_last()
        for i in range(0, num_rays, num_rays_per_chunk):
            start_idx = i
            end_idx = i + num_rays_per_chunk
            ray_bundle = camera_ray_bundle.get_row_major_sliced_ray_bundle(start_idx, end_idx)
            grad_out_chunk = grad_out.view(-1, grad_out.shape[-1])[start_idx: end_idx]

            if (not is_last or end_idx < num_rays) and hasattr(self._model, 'no_sync'):
                with self._model.no_sync():
                    backward_iter(ray_bundle, grad_out_chunk)
            else:
                backward_iter(ray_bundle, grad_out_chunk)

        # unscale input if input required_grad. Because input is managed and optimized by Dr.Jit
        self.model.grad_scaler.unscale_(dummy_optimizer)
        if self.model.grad_scaler.is_enabled():
            optimizer_states = self.model.grad_scaler._per_optimizer_states  # noqa
            id_opt = id(dummy_optimizer)
            if id_opt in optimizer_states:
                found_inf = cast(
                    torch.Tensor,
                    sum([
                        t.to(self.device, non_blocking=True)
                        for t in optimizer_states[id_opt]["found_inf_per_device"].values()
                    ])
                )
                del optimizer_states[id_opt]
                if found_inf:
                    def clear_infinite(x):
                        invalid_mask = ~torch.isfinite(x)
                        x[invalid_mask] = 0
                        return int(invalid_mask.sum())

                    inf_cnt = clear_infinite(camera_ray_bundle.origins.grad)
                    inf_cnt += clear_infinite(camera_ray_bundle.directions.grad)
                    CONSOLE.log(f'[bold red]found {inf_cnt} inf in NeRF inputs, reset grad to 0...')

        loss = torch.sum(origins * camera_ray_bundle.origins.grad) + torch.sum(
            directions * camera_ray_bundle.directions.grad)
        if loss.requires_grad:
            loss.backward()

    def set_ddp_period(self):
        self._ddp_cd = self.opt_config.batch_size

    def ddp_last(self):
        if self._ddp_cd > 0:
            self._ddp_cd -= 1
        is_last = self._ddp_cd == 0
        return is_last

    def set_light_axis_angle(self, axis: List[float], angle: float) -> None:
        params = mi.traverse(self.sdf_scene.environment())
        params['to_world'] = mi.Transform4f.translate(0.5).rotate(axis=axis, angle=angle).translate(-0.5)
        params.update()

    @profiler.time_function
    def get_average_eval_image_metrics(
            self, step: Optional[int] = None, output_path: Optional[pathlib.Path] = None, get_std: bool = False
    ):
        """Iterate over all the images in the eval dataset and get the average.

        Args:
            step: current training step
            output_path: optional path to save rendered images to
            get_std: Set True if you want to return std with the mean metric.

        Returns:
            metrics_dict: dictionary of metrics
        """
        if not self.config.override_eval_images_metrics:
            return super().get_average_eval_image_metrics(step, output_path, get_std)
        self.eval()
        metrics_dict_list = []
        assert isinstance(self.datamanager, VanillaDataManager)
        num_images = len(self.datamanager.valid_indices)
        with Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TimeElapsedColumn(),
                MofNCompleteColumn(),
                transient=True,
        ) as progress:
            task = progress.add_task("[green]Evaluating all eval images...", total=num_images)
            eval_cameras = self.datamanager.mi_train_dataset.cameras.to(self.device)
            for valid_index in self.datamanager.valid_indices:
                # time this the following line
                inner_start = time()
                batch = self.datamanager.cached_train[valid_index]
                height, width = batch['image'].shape[:2]
                num_rays = height * width
                outputs = self.render_camera_outputs(eval_cameras, batch['image_idx'])
                img_before = None
                if self.config.use_occlusion_image:
                    occlusion = mi.TensorXf(batch['occlusion'].float().to(self.device))
                    occlusion_mask = mi.TensorXf(batch['occlusion_mask'].float().to(self.device))
                    background = mi.TensorXf(batch['background'].float().to(self.device))
                    img = mi.TensorXf(outputs['rgb'])
                    mask = mi.TensorXf(outputs['mask'])
                    img = img + (1 - mask[..., None]) * background
                    img = occlusion + (1 - occlusion_mask) * img
                    img_before = outputs['rgb']
                    outputs['rgb'] = img.torch()
                metrics_dict, images_dict = self.model.get_image_metrics_and_images(outputs, batch)
                if self.config.use_occlusion_image:
                    images_dict.update({
                        "before_occlusion_rgba": torch.cat([linear_to_srgb_torch(img_before), outputs['mask']], dim=-1)
                    })

                def imwrite(image_path, x):
                    if x.dtype in [np.float32, np.float64]:
                        x = (x * 255).astype(np.uint8)
                    iio.imwrite(image_path, x)

                if output_path is not None:
                    for key, val in images_dict.items():
                        imwrite(output_path / "{0:06d}-{1}.png".format(batch['image_idx'], key),
                                val.cpu().numpy())
                assert "num_rays_per_sec" not in metrics_dict
                metrics_dict["num_rays_per_sec"] = num_rays / (time() - inner_start)
                fps_str = "fps"
                assert fps_str not in metrics_dict
                metrics_dict[fps_str] = metrics_dict["num_rays_per_sec"] / (height * width)
                metrics_dict_list.append(metrics_dict)
                progress.advance(task)
        # average the metrics list
        metrics_dict = {}
        for key in metrics_dict_list[0].keys():
            if get_std:
                key_std, key_mean = torch.std_mean(
                    torch.tensor([metrics_dict[key] for metrics_dict in metrics_dict_list])
                )
                metrics_dict[key] = float(key_mean)
                metrics_dict[f"{key}_std"] = float(key_std)
            else:
                metrics_dict[key] = float(
                    torch.mean(torch.tensor([metrics_dict[key] for metrics_dict in metrics_dict_list]))
                )
        self.train()
        return metrics_dict
