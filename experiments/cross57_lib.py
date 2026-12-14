"""§5.7 shared numerical helpers: ellipse geometry, disk nodes, table
interpolation.  Pure NumPy/SciPy; no model access."""
import numpy as np


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def ellipse_params(light):
    m = light["meta"]
    cen = np.asarray(m["boundary_center"], np.float64)
    u = np.asarray(m["boundary_u"], np.float64)
    u = u / np.linalg.norm(u)
    a, b, phi = float(m["a"]), float(m["b"]), float(m["phi"])
    tmp = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, tmp); e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    f1 = np.cos(phi) * e1 + np.sin(phi) * e2
    f2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    return dict(cen=cen, u=u, f1=f1, f2=f2, a=a, b=b)


def inside(P, D, el):
    du = D @ el["u"]
    den = np.where(np.abs(du) > 1e-9, du, 1e-9)
    t = ((el["cen"][None, :] - P) @ el["u"]) / den
    X = P + t[:, None] * D - el["cen"][None, :]
    U = X @ el["f1"]; V = X @ el["f2"]
    ok = (du > 1e-6) & (t > 0) & ((U / el["a"]) ** 2 + (V / el["b"]) ** 2 <= 1.0)
    return ok, t, U, V


def norm_coords(P, D, el):
    ok, t, U, V = inside(P, D, el)
    return ok, np.stack([U / el["a"], V / el["b"]], 1), t


def disk_centers(n=64):
    z = 2 * (np.arange(n) + .5) / n - 1
    xy = np.stack(np.meshgrid(z, z, indexing="xy"), -1).reshape(-1, 2)
    return xy[(xy ** 2).sum(1) < 1]


def lamp_points(xy, el):
    return (el["cen"][None, :] + el["a"] * xy[:, :1] * el["f1"][None, :]
            + el["b"] * xy[:, 1:] * el["f2"][None, :])


class Marginal:
    """4-neighbour inverse-square interpolation on fixed nodes.

    node / value are (N,3) and (N,3) in the shared normalized/metric space.
    A query farther than `max_dist` from every node is uncovered.
    """

    def __init__(self, nodes, values, max_dist=None):
        from scipy.spatial import cKDTree
        self.nodes = np.asarray(nodes, np.float64)
        self.values = np.asarray(values, np.float64)
        self.tree = cKDTree(self.nodes)
        self.max_dist = max_dist

    def __call__(self, q, k=4):
        q = np.asarray(q, np.float64)
        if len(q) == 0:
            return np.zeros((0, self.values.shape[1])), np.zeros(0, bool)
        d, idx = self.tree.query(q, k=min(k, len(self.nodes)))
        d = np.atleast_2d(d); idx = np.atleast_2d(idx)
        if d.shape[0] != len(q):
            d = d.T; idx = idx.T
        exact = d[:, 0] < 1e-12
        w = 1.0 / np.maximum(d, 1e-12) ** 2
        w[exact] = 0.0
        w[exact, 0] = 1.0
        val = np.einsum("nk,nkc->nc", w, self.values[idx]) / w.sum(1, keepdims=True)
        covered = np.ones(len(q), bool)
        if self.max_dist is not None:
            covered = d[:, 0] <= self.max_dist
        return val, covered


def direction_chord(omega):
    """omega must be unit (M,3).  Chord distance between unit directions."""
    check(np.max(np.abs(np.linalg.norm(omega, axis=1) - 1)) < 1e-5, "unit omega")
    return omega


def load_table(path):
    return dict(np.load(path))
