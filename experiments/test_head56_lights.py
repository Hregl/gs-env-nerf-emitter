"""§5.6 regression tests for the near-only G/U construction and the SH guard."""
import json
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, r"D:/projPaperNew/experiments")
import head_55_lib as lib
import head56 as ref


class TestNearOnly(unittest.TestCase):
    def _ck(self):
        g = torch.Generator().manual_seed(56)
        sh = torch.randn(ref.N, 3, 3, generator=g) * 0.1
        sh[:ref.START, 0, :] += 1.5          # shell: bright
        sh[ref.START:, 0, :] = -0.5          # near: dark by default
        near = torch.tensor([2.0, 3.0, 4.0])
        for j in (4607, 4610, 4611, 4613, 4614):
            sh[j, 0, :] = (near - 0.5) / ref.C0
        return {"sh": sh.float(), "meta": {"a": 1.0}}

    def test_lights_from_q_near_only(self):
        ck = self._ck()
        e0 = lib.emission(ck).numpy()
        meta = {"D": [4610, 4614], "centre": 4612, "H": [4607, 4611, 4613],
                "beta": 0.5, "rows": {"C": {"M": [0.0, 0.0, 0.0], "q_centre": 1.0},
                                      "L": {"H_scale": [1.0, 1.0, 1.0]}}}
        q = np.full(13, 1e-4)
        lib.load_ck = lambda path=lib.BASE: ck  # isolate from disk
        e, g, EA, EB = lib.lights_from_q(q, meta)
        b = e0.copy()
        for j in meta["D"]:
            b[j] *= 1 - meta["beta"]
        np.testing.assert_array_equal(e["G"][:ref.START].numpy(), e0[:ref.START])
        np.testing.assert_array_equal(e["U"][:ref.START].numpy(), e0[:ref.START])
        np.testing.assert_allclose(e["G"][ref.START:].numpy(),
                                   e0[ref.START:] * g.numpy(), rtol=1e-12)
        np.testing.assert_allclose(e["U"][ref.START:].numpy(),
                                   b[ref.START:] / g.numpy(), rtol=1e-12)

    def test_old_whole_table_is_rejected(self):
        ck = self._ck()
        sh = np.asarray(ck["sh"].numpy())
        near = lib.emission(ck).numpy()[ref.START:]
        bad = sh.copy()
        bad *= np.float32(0.9)                 # the archived whole-table mistake
        with self.assertRaises(ValueError):
            ref.check_sh(sh, bad, near)


if __name__ == "__main__":
    unittest.main()
