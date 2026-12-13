// §5.2.6 fused forward kernel: one thread per ray; stream the candidate list,
// keep the two smallest support hits, compose with the two-hit model.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fast_fwd_kernel(
    const double* __restrict__ o, const double* __restrict__ d,
    const double* __restrict__ centers, const double* __restrict__ sigma2,
    const double* __restrict__ support2, const double* __restrict__ opac,
    const double* __restrict__ e, const unsigned char* __restrict__ local,
    const unsigned char* __restrict__ keep,
    const int64_t* __restrict__ idx, const unsigned char* __restrict__ mask,
    int m, int k, int N, double alpha_clamp, double cutoff,
    double* __restrict__ out, int64_t* __restrict__ ids_out,
    unsigned char* __restrict__ valid_out)
{
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= m) return;
  const double ox = o[3*r], oy = o[3*r+1], oz = o[3*r+2];
  const double dx = d[3*r], dy = d[3*r+1], dz = d[3*r+2];
  const double a = dx*dx + dy*dy + dz*dz;
  double best0 = 1e300, best1 = 1e300;
  int64_t id0 = -1, id1 = -1;
  const int64_t* row = idx + (int64_t)r * k;
  const unsigned char* mrow = mask + (long)r * k;
  for (int c = 0; c < k; ++c) {
    if (!mrow[c]) continue;
    const int64_t gi = row[c];
    if (gi < 0 || gi >= N) continue;
    const double cx = centers[3*gi], cy = centers[3*gi+1], cz = centers[3*gi+2];
    const double vx = ox - cx, vy = oy - cy, vz = oz - cz;
    const double b = vx*dx + vy*dy + vz*dz;
    const double cc = vx*vx + vy*vy + vz*vz - support2[gi];
    const double disc = b*b - a*cc;
    if (!(disc > 0.0) || !(a > 0.0) || !(cc > 0.0)) continue;
    const double t = (-b - sqrt(disc)) / a;
    if (!(t > 0.0)) continue;
    if (t < best0) { best1 = best0; id1 = id0; best0 = t; id0 = gi; }
    else if (t < best1) { best1 = t; id1 = gi; }
  }
  double L0 = 0.0, L1 = 0.0, L2 = 0.0, beta = 1.0;
  const bool kp = keep[r] != 0;
  ids_out[2*r] = 0; ids_out[2*r+1] = 0;
  valid_out[2*r] = 0; valid_out[2*r+1] = 0;
  for (int s = 0; s < 2; ++s) {
    const int64_t gi = (s == 0) ? id0 : id1;
    if (gi < 0) continue;
    const double cx = centers[3*gi], cy = centers[3*gi+1], cz = centers[3*gi+2];
    const double vx = ox - cx, vy = oy - cy, vz = oz - cz;
    const double b = vx*dx + vy*dy + vz*dz;
    const double tp = -b / a;
    const double px = vx + tp*dx, py = vy + tp*dy, pz = vz + tp*dz;
    const double dens = exp(-0.5 * (px*px + py*py + pz*pz) / sigma2[gi]);
    const double al = fmin(opac[gi] * dens, alpha_clamp);
    double w = beta * al;
    if (local[gi] && !kp) w = 0.0;
    L0 += w * e[3*gi]; L1 += w * e[3*gi+1]; L2 += w * e[3*gi+2];
    beta *= (1.0 - al);
    ids_out[2*r+s] = gi;
    valid_out[2*r+s] = 1;
    if (beta <= cutoff) break;
  }
  out[3*r] = L0; out[3*r+1] = L1; out[3*r+2] = L2;
}

std::vector<torch::Tensor> fast_forward(
    torch::Tensor o, torch::Tensor d, torch::Tensor centers,
    torch::Tensor sigma2, torch::Tensor support2, torch::Tensor opac,
    torch::Tensor e, torch::Tensor local, torch::Tensor keep,
    torch::Tensor idx, torch::Tensor mask, double alpha_clamp, double cutoff)
{
  const int m = o.size(0), k = idx.size(1), N = centers.size(0);
  auto out = torch::zeros({m, 3}, o.options().dtype(torch::kFloat64));
  auto ids = torch::zeros({m, 2}, idx.options());
  auto valid = torch::zeros({m, 2}, o.options().dtype(torch::kUInt8));
  const int threads = 128;
  const int blocks = (m + threads - 1) / threads;
  fast_fwd_kernel<<<blocks, threads>>>(
      o.data_ptr<double>(), d.data_ptr<double>(),
      centers.data_ptr<double>(), sigma2.data_ptr<double>(),
      support2.data_ptr<double>(), opac.data_ptr<double>(), e.data_ptr<double>(),
      local.data_ptr<unsigned char>(), keep.data_ptr<unsigned char>(),
      idx.data_ptr<int64_t>(), mask.data_ptr<unsigned char>(),
      m, k, N, alpha_clamp, cutoff,
      out.data_ptr<double>(), ids.data_ptr<int64_t>(), valid.data_ptr<unsigned char>());
  return {out, ids, valid};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mm) {
  mm.def("fast_forward", &fast_forward, "fused forward");
}
