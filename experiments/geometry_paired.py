"""Geometry proxy for the 96-step paired checkpoints: SDF/albedo change vs v3."""
import json
import os

import torch

V3 = 'outputs/synthetic/head_staircase_v2/sdf-nerfacto/v3/nerfstudio_models/step-000002319.ckpt'
GROUPS = {
    'gs96c': 'outputs/synthetic/head_staircase_v2_gs96c/sdf-nerfacto/gs96c/nerfstudio_models',
    'nerf96c': 'outputs/synthetic/head_staircase_v2_nerf96c/sdf-nerfacto/nerf96c/nerfstudio_models',
}
STEPS = [2330, 2352, 2384, 2415]


def main():
    a = torch.load(V3, map_location='cpu', weights_only=False)['pipeline']
    sdf0 = a['SamplingIntegrator.sdf.data'].numpy()[..., 0]
    zero = abs(sdf0) < 0.01
    out = {}
    for g, d in GROUPS.items():
        out[g] = {}
        for st in STEPS:
            p = os.path.join(d, f'step-{st:09d}.ckpt')
            if not os.path.exists(p):
                out[g][st] = None
                continue
            b = torch.load(p, map_location='cpu', weights_only=False)['pipeline']
            ds = (b['SamplingIntegrator.sdf.data'].numpy()[..., 0] - sdf0)
            da = (b['diffuse-bsdf.reflectance.volume.data'].numpy() -
                  a['diffuse-bsdf.reflectance.volume.data'].numpy())
            out[g][st] = {
                'sdf_mean_abs': float(abs(ds).mean()),
                'sdf_zero_mean_abs': float(abs(ds[zero]).mean()),
                'sdf_max_abs': float(abs(ds).max()),
                'albedo_mean_abs': float(abs(da).mean()),
            }
            print(g, st, json.dumps(out[g][st]), flush=True)
    with open('results/geometry_paired.json', 'w') as fh:
        json.dump(out, fh, indent=2)


if __name__ == '__main__':
    main()
