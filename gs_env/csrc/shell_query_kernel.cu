// §5.3 fused shell-indexed forward kernel (one thread per ray).
//
// mode 0: bin the raw ray direction (original AngularIndex geometry)
// mode 1: bin the forward shell-exit direction (ShellExitIndex)
//
// The kernel reads the bin table directly from GPU memory: no per-ray
// candidate tensor, no host round trip.  It keeps the two nearest valid
// support hits over (bin candidates + the near Gaussians), then evaluates
// the density/alpha/emission of those two and composes front-to-back with
// the deployed cutoff, alpha clamp and ellipse-boundary rule.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <cstdint>
#include <c10/cuda/CUDAException.h>
#include <cstdlib>
#include <cstdio>

struct Bnd { double cen[3], u[3], f1[3], f2[3], a, b; };

__device__ __forceinline__ bool hit_t(const double ox, const double oy, const double oz,
                                     const double dx, const double dy, const double dz,
                                     const double a, const double cx, const double cy,
                                     const double cz, const double sup2, double& t) {
  const double vx = ox - cx, vy = oy - cy, vz = oz - cz;
  const double b = vx * dx + vy * dy + vz * dz;
  const double c = vx * vx + vy * vy + vz * vz - sup2;
  const double disc = b * b - a * c;
  if (!(disc > 0.0) || !(c > 0.0)) return false;
  t = (-b - sqrt(disc)) / a;
  return t > 0.0;
}

// the real entry point (kept separate so the launcher below stays readable)
__global__ void shell_fwd(
    const double* __restrict__ o, const double* __restrict__ d, int n_rays,
    const double* __restrict__ cen_s, const double* __restrict__ sig2_s,
    const double* __restrict__ opac_s, const double* __restrict__ e_s,
    const int* __restrict__ lists, const int* __restrict__ counts,
    int n_shell, int k_bin, int n_az, int n_el, int mode,
    const double* __restrict__ cen_n, const double* __restrict__ sig2_n,
    const double* __restrict__ opac_n, const double* __restrict__ e_n,
    int n_near, const int* __restrict__ gmap, const double* __restrict__ bnd, double R, double B,
    double alpha_clamp, double cutoff, int dbg,
    double* __restrict__ out, int* __restrict__ ids_out,
    unsigned char* __restrict__ valid_out, unsigned char* __restrict__ keep_out,
    unsigned char* __restrict__ fb_out)
{
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_rays) return;
  const double ox = o[3 * r], oy = o[3 * r + 1], oz = o[3 * r + 2];
  const double dx = d[3 * r], dy = d[3 * r + 1], dz = d[3 * r + 2];
  const double a = dx * dx + dy * dy + dz * dz;

  // ---- ellipse boundary: emission survives unless the positive intersection
  //      with the lamp plane is outside the ellipse (local Gaussians only)
  const double du = dx * bnd[3] + dy * bnd[4] + dz * bnd[5];
  const double den = (fabs(du) > 1e-9) ? du : 1e-9;
  const double tpl = ((bnd[0] - ox) * bnd[3] + (bnd[1] - oy) * bnd[4] +
                      (bnd[2] - oz) * bnd[5]) / den;
  const double xx = ox + tpl * dx - bnd[0];
  const double xy = oy + tpl * dy - bnd[1];
  const double xz = oz + tpl * dz - bnd[2];
  const double X = xx * bnd[6] + xy * bnd[7] + xz * bnd[8];
  const double Y = xx * bnd[9] + xy * bnd[10] + xz * bnd[11];
  const bool pos = (du > 1e-6) && (tpl > 0.0);
  const bool outside = pos && ((X / bnd[12]) * (X / bnd[12]) + (Y / bnd[13]) * (Y / bnd[13]) > 1.0);
  const unsigned char keep = outside ? 0 : 1;

  // ---- bin
  int bin = -1;
  if (mode == 1) {
    const double rr = ox * ox + oy * oy + oz * oz;
    const double bb = ox * dx + oy * dy + oz * dz;
    const double cc = rr - R * R;
    const double disc = bb * bb - a * cc;
    if (!(disc > 0.0) || !(cc < 0.0) || !(rr <= B * B)) {
      fb_out[r] = 1; out[3 * r] = 0; out[3 * r + 1] = 0; out[3 * r + 2] = 0;
      ids_out[2 * r] = 0; ids_out[2 * r + 1] = 0;
      valid_out[2 * r] = 0; valid_out[2 * r + 1] = 0; keep_out[r] = keep;
      return;
    }
    const double te = (-bb + sqrt(disc)) / a;
    const double px = ox + te * dx, py = oy + te * dy, pz = oz + te * dz;
    const double pn = sqrt(px * px + py * py + pz * pz);
    const double ux = px / pn, uy = py / pn, uz = pz / pn;
    double az = atan2(uy, ux);
    if (az < 0) az += 2.0 * M_PI;
    double el = asin(fmin(1.0, fmax(-1.0, uz)));
    int ia = (int)(az * (n_az / (2.0 * M_PI)));
    int ie = (int)((el + M_PI * 0.5) * (n_el / M_PI));
    ia = ia < 0 ? 0 : (ia >= n_az ? n_az - 1 : ia);
    ie = ie < 0 ? 0 : (ie >= n_el ? n_el - 1 : ie);
    bin = ia + ie * n_az;
  } else {
    const double dn = sqrt(a);
    if (!(dn > 0.0)) {
      fb_out[r] = 1; out[3 * r] = 0; out[3 * r + 1] = 0; out[3 * r + 2] = 0;
      ids_out[2 * r] = 0; ids_out[2 * r + 1] = 0;
      valid_out[2 * r] = 0; valid_out[2 * r + 1] = 0; keep_out[r] = keep;
      return;
    }
    const double ux = dx / dn, uy = dy / dn, uz = dz / dn;
    double az = atan2(uy, ux);
    if (az < 0) az += 2.0 * M_PI;
    double el = asin(fmin(1.0, fmax(-1.0, uz)));
    int ia = (int)(az * (n_az / (2.0 * M_PI)));
    int ie = (int)((el + M_PI * 0.5) * (n_el / M_PI));
    ia = ia < 0 ? 0 : (ia >= n_az ? n_az - 1 : ia);
    ie = ie < 0 ? 0 : (ie >= n_el ? n_el - 1 : ie);
    bin = ia + ie * n_az;
  }
  fb_out[r] = 0;

  // ---- nearest two support hits
  double best0 = 1e300, best1 = 1e300;
  int id0 = -1, id1 = -1, loc0 = 0, loc1 = 0;
  const int n_bins = n_az * n_el;
  const bool bin_ok = (bin >= 0) && (bin < n_bins);
  const int cnt = bin_ok ? counts[bin] : 0;
  const int* row = lists + (int64_t)(bin_ok ? bin : 0) * k_bin;
  double t;
  for (int c = 0; c < cnt; ++c) {
    const int gi = row[c];
    if (gi < 0 || gi >= n_shell) continue;
    const double sup2 = 3.0 * 3.0 * sig2_s[gi];
    if (hit_t(ox, oy, oz, dx, dy, dz, a, cen_s[3 * gi], cen_s[3 * gi + 1],
              cen_s[3 * gi + 2], sup2, t)) {
      if (t < best0) { best1 = best0; id1 = id0; loc1 = loc0; best0 = t; id0 = gi; loc0 = 0; }
      else if (t < best1) { best1 = t; id1 = gi; loc1 = 0; }
    }
  }
  for (int j = 0; j < n_near; ++j) {
    const double sup2 = 3.0 * 3.0 * sig2_n[j];
    if (hit_t(ox, oy, oz, dx, dy, dz, a, cen_n[3 * j], cen_n[3 * j + 1],
              cen_n[3 * j + 2], sup2, t)) {
      if (t < best0) { best1 = best0; id1 = id0; loc1 = loc0; best0 = t; id0 = j; loc0 = 1; }
      else if (t < best1) { best1 = t; id1 = j; loc1 = 1; }
    }
  }
  // ---- compose the two hits (front to back, cutoff, boundary rule)
  double L0 = 0.0, L1v = 0.0, L2 = 0.0, beta = 1.0;
  unsigned char v0 = 0, v1 = 0;
  for (int s = 0; s < 2; ++s) {
    const int id = (s == 0) ? id0 : id1;
    if (id < 0) continue;
    const int local = (s == 0) ? loc0 : loc1;
    const double cx = local ? cen_n[3 * id] : cen_s[3 * id];
    const double cy = local ? cen_n[3 * id + 1] : cen_s[3 * id + 1];
    const double cz = local ? cen_n[3 * id + 2] : cen_s[3 * id + 2];
    const double s2 = local ? sig2_n[id] : sig2_s[id];
    const double op = local ? opac_n[id] : opac_s[id];
    const double vx = ox - cx, vy = oy - cy, vz = oz - cz;
    const double b = vx * dx + vy * dy + vz * dz;
    const double tp = -b / a;
    const double px = vx + tp * dx, py = vy + tp * dy, pz = vz + tp * dz;
    const double dens = exp(-0.5 * (px * px + py * py + pz * pz) / s2);
    const double alpha = fmin(op * dens, alpha_clamp);
    double w = beta * alpha;
    if (local && !keep) w = 0.0;
    L0 += w * (local ? e_n[3 * id] : e_s[3 * id]);
    L1v += w * (local ? e_n[3 * id + 1] : e_s[3 * id + 1]);
    L2 += w * (local ? e_n[3 * id + 2] : e_s[3 * id + 2]);
    if (s == 0) { v0 = 1; }
    else { v1 = 1; }
    beta *= (1.0 - alpha);
    if (beta <= cutoff) break;
  }
  out[3 * r] = L0; out[3 * r + 1] = L1v; out[3 * r + 2] = L2;
  // global ids: shell ids map to global rows, near ids are flagged by adding
  // the shell count (the caller subtracts it to recover the global row)
  ids_out[2 * r] = v0 ? gmap[loc0 ? (n_shell + id0) : id0] : -1;
  ids_out[2 * r + 1] = v1 ? gmap[loc1 ? (n_shell + id1) : id1] : -1;
  valid_out[2 * r] = v0; valid_out[2 * r + 1] = v1;
  keep_out[r] = keep;
}

std::vector<torch::Tensor> shell_forward(
    torch::Tensor o, torch::Tensor d,
    torch::Tensor cen_s, torch::Tensor sig2_s, torch::Tensor opac_s, torch::Tensor e_s,
    torch::Tensor lists, torch::Tensor counts,
    int64_t n_az, int64_t n_el, int64_t mode, int64_t block,
    torch::Tensor cen_n, torch::Tensor sig2_n, torch::Tensor opac_n, torch::Tensor e_n,
    torch::Tensor gmap, torch::Tensor bnd, double R, double B, double alpha_clamp,
    double cutoff, int64_t dbg)
{
  const int m = o.size(0);
  auto out = torch::zeros({m, 3}, o.options());
  auto ids = torch::full({m, 2}, -1, o.options().dtype(torch::kInt32));
  auto valid = torch::zeros({m, 2}, o.options().dtype(torch::kUInt8));
  auto keep = torch::zeros({m}, o.options().dtype(torch::kUInt8));
  auto fb = torch::zeros({m}, o.options().dtype(torch::kUInt8));
  if (m == 0) return {out, ids, valid, keep, fb};
  TORCH_CHECK(bnd.numel() == 14, "boundary tensor must have 14 entries");
#ifdef SKIP_KERNEL
  return {out, ids, valid, keep, fb};
#endif
  const int threads = (int)block;
  const int blocks = (m + threads - 1) / threads;
  shell_fwd<<<blocks, threads>>>(
      o.data_ptr<double>(), d.data_ptr<double>(), m,
      cen_s.data_ptr<double>(), sig2_s.data_ptr<double>(),
      opac_s.data_ptr<double>(), e_s.data_ptr<double>(),
      lists.data_ptr<int>(), counts.data_ptr<int>(),
      (int)cen_s.size(0), (int)lists.size(1), (int)n_az, (int)n_el, (int)mode,
      cen_n.data_ptr<double>(), sig2_n.data_ptr<double>(),
      opac_n.data_ptr<double>(), e_n.data_ptr<double>(), (int)cen_n.size(0),
      gmap.data_ptr<int>(), bnd.data_ptr<double>(), R, B, alpha_clamp, cutoff, dbg,
      out.data_ptr<double>(), ids.data_ptr<int>(), valid.data_ptr<unsigned char>(),
      keep.data_ptr<unsigned char>(), fb.data_ptr<unsigned char>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, ids, valid, keep, fb};
}

// §5.9 directional forward kernel: identical traversal/composition to
// shell_fwd, except that a near hit on local row id uses its 4-coefficient
// direction model instead of the constant emitted e_n:
//   u = d/|d|; s = tanh(-(u.f1)/width); t = tanh(-(u.f2)/width)
//   B = 0.25[(1-s)(1-t), (1-s)(1+t), (1+s)(1-t), (1+s)(1+t)]
//   e_local(u) = sum_k B_k * coef[id,k,c]
// Shell rows and all hit selection/occlusion/keep/cutoff stay unchanged.
__global__ void shell_fwd_dir(
    const double* __restrict__ o, const double* __restrict__ d, int n_rays,
    const double* __restrict__ cen_s, const double* __restrict__ sig2_s,
    const double* __restrict__ opac_s, const double* __restrict__ e_s,
    const int* __restrict__ lists, const int* __restrict__ counts,
    int n_shell, int k_bin, int n_az, int n_el, int mode,
    const double* __restrict__ cen_n, const double* __restrict__ sig2_n,
    const double* __restrict__ opac_n, const double* __restrict__ e_n,
    int n_near, const int* __restrict__ gmap, const double* __restrict__ bnd, double R, double B,
    double alpha_clamp, double cutoff, int dbg,
    const double* __restrict__ dir_coef, const double* __restrict__ dir_axes,
    double dir_width,
    double* __restrict__ out, int* __restrict__ ids_out,
    unsigned char* __restrict__ valid_out, unsigned char* __restrict__ keep_out,
    unsigned char* __restrict__ fb_out)
{
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_rays) return;
  const double ox = o[3 * r], oy = o[3 * r + 1], oz = o[3 * r + 2];
  const double dx = d[3 * r], dy = d[3 * r + 1], dz = d[3 * r + 2];
  const double a = dx * dx + dy * dy + dz * dz;

  const double du = dx * bnd[3] + dy * bnd[4] + dz * bnd[5];
  const double den = (fabs(du) > 1e-9) ? du : 1e-9;
  const double tpl = ((bnd[0] - ox) * bnd[3] + (bnd[1] - oy) * bnd[4] +
                      (bnd[2] - oz) * bnd[5]) / den;
  const double xx = ox + tpl * dx - bnd[0];
  const double xy = oy + tpl * dy - bnd[1];
  const double xz = oz + tpl * dz - bnd[2];
  const double X = xx * bnd[6] + xy * bnd[7] + xz * bnd[8];
  const double Y = xx * bnd[9] + xy * bnd[10] + xz * bnd[11];
  const bool pos = (du > 1e-6) && (tpl > 0.0);
  const bool outside = pos && ((X / bnd[12]) * (X / bnd[12]) + (Y / bnd[13]) * (Y / bnd[13]) > 1.0);
  const unsigned char keep = outside ? 0 : 1;

  int bin = -1;
  if (mode == 1) {
    const double rr = ox * ox + oy * oy + oz * oz;
    const double bb = ox * dx + oy * dy + oz * dz;
    const double cc = rr - R * R;
    const double disc = bb * bb - a * cc;
    if (!(disc > 0.0) || !(cc < 0.0) || !(rr <= B * B)) {
      fb_out[r] = 1; out[3 * r] = 0; out[3 * r + 1] = 0; out[3 * r + 2] = 0;
      ids_out[2 * r] = 0; ids_out[2 * r + 1] = 0;
      valid_out[2 * r] = 0; valid_out[2 * r + 1] = 0; keep_out[r] = keep;
      return;
    }
    const double te = (-bb + sqrt(disc)) / a;
    const double px = ox + te * dx, py = oy + te * dy, pz = oz + te * dz;
    const double pn = sqrt(px * px + py * py + pz * pz);
    const double ux = px / pn, uy = py / pn, uz = pz / pn;
    double az = atan2(uy, ux);
    if (az < 0) az += 2.0 * M_PI;
    double el = asin(fmin(1.0, fmax(-1.0, uz)));
    int ia = (int)(az * (n_az / (2.0 * M_PI)));
    int ie = (int)((el + M_PI * 0.5) * (n_el / M_PI));
    ia = ia < 0 ? 0 : (ia >= n_az ? n_az - 1 : ia);
    ie = ie < 0 ? 0 : (ie >= n_el ? n_el - 1 : ie);
    bin = ia + ie * n_az;
  } else {
    const double dn = sqrt(a);
    if (!(dn > 0.0)) {
      fb_out[r] = 1; out[3 * r] = 0; out[3 * r + 1] = 0; out[3 * r + 2] = 0;
      ids_out[2 * r] = 0; ids_out[2 * r + 1] = 0;
      valid_out[2 * r] = 0; valid_out[2 * r + 1] = 0; keep_out[r] = keep;
      return;
    }
    const double ux = dx / dn, uy = dy / dn, uz = dz / dn;
    double az = atan2(uy, ux);
    if (az < 0) az += 2.0 * M_PI;
    double el = asin(fmin(1.0, fmax(-1.0, uz)));
    int ia = (int)(az * (n_az / (2.0 * M_PI)));
    int ie = (int)((el + M_PI * 0.5) * (n_el / M_PI));
    ia = ia < 0 ? 0 : (ia >= n_az ? n_az - 1 : ia);
    ie = ie < 0 ? 0 : (ie >= n_el ? n_el - 1 : ie);
    bin = ia + ie * n_az;
  }
  fb_out[r] = 0;

  double best0 = 1e300, best1 = 1e300;
  int id0 = -1, id1 = -1, loc0 = 0, loc1 = 0;
  const int n_bins = n_az * n_el;
  const bool bin_ok = (bin >= 0) && (bin < n_bins);
  const int cnt = bin_ok ? counts[bin] : 0;
  const int* row = lists + (int64_t)(bin_ok ? bin : 0) * k_bin;
  double t;
  for (int c = 0; c < cnt; ++c) {
    const int gi = row[c];
    if (gi < 0 || gi >= n_shell) continue;
    const double sup2 = 3.0 * 3.0 * sig2_s[gi];
    if (hit_t(ox, oy, oz, dx, dy, dz, a, cen_s[3 * gi], cen_s[3 * gi + 1],
              cen_s[3 * gi + 2], sup2, t)) {
      if (t < best0) { best1 = best0; id1 = id0; loc1 = loc0; best0 = t; id0 = gi; loc0 = 0; }
      else if (t < best1) { best1 = t; id1 = gi; loc1 = 0; }
    }
  }
  for (int j = 0; j < n_near; ++j) {
    const double sup2 = 3.0 * 3.0 * sig2_n[j];
    if (hit_t(ox, oy, oz, dx, dy, dz, a, cen_n[3 * j], cen_n[3 * j + 1],
              cen_n[3 * j + 2], sup2, t)) {
      if (t < best0) { best1 = best0; id1 = id0; loc1 = loc0; best0 = t; id0 = j; loc0 = 1; }
      else if (t < best1) { best1 = t; id1 = j; loc1 = 1; }
    }
  }
  double L0 = 0.0, L1v = 0.0, L2 = 0.0, beta = 1.0;
  unsigned char v0 = 0, v1 = 0;
  const double dn = sqrt(a);
  const double ux = dx / dn, uy = dy / dn, uz = dz / dn;
  const double sdir = tanh(-(ux * dir_axes[0] + uy * dir_axes[1] + uz * dir_axes[2]) / dir_width);
  const double tdir = tanh(-(ux * dir_axes[3] + uy * dir_axes[4] + uz * dir_axes[5]) / dir_width);
  const double B0 = 0.25 * (1.0 - sdir) * (1.0 - tdir);
  const double B1 = 0.25 * (1.0 - sdir) * (1.0 + tdir);
  const double B2 = 0.25 * (1.0 + sdir) * (1.0 - tdir);
  const double B3 = 0.25 * (1.0 + sdir) * (1.0 + tdir);
  for (int s = 0; s < 2; ++s) {
    const int id = (s == 0) ? id0 : id1;
    if (id < 0) continue;
    const int local = (s == 0) ? loc0 : loc1;
    const double cx = local ? cen_n[3 * id] : cen_s[3 * id];
    const double cy = local ? cen_n[3 * id + 1] : cen_s[3 * id + 1];
    const double cz = local ? cen_n[3 * id + 2] : cen_s[3 * id + 2];
    const double s2 = local ? sig2_n[id] : sig2_s[id];
    const double op = local ? opac_n[id] : opac_s[id];
    const double vx = ox - cx, vy = oy - cy, vz = oz - cz;
    const double b = vx * dx + vy * dy + vz * dz;
    const double tp = -b / a;
    const double px = vx + tp * dx, py = vy + tp * dy, pz = vz + tp * dz;
    const double dens = exp(-0.5 * (px * px + py * py + pz * pz) / s2);
    const double alpha = fmin(op * dens, alpha_clamp);
    double w = beta * alpha;
    if (local && !keep) w = 0.0;
    double e0v, e1v, e2v;
    if (local) {
      const double* cf = dir_coef + (size_t)id * 12;
      e0v = B0 * cf[0] + B1 * cf[3] + B2 * cf[6] + B3 * cf[9];
      e1v = B0 * cf[1] + B1 * cf[4] + B2 * cf[7] + B3 * cf[10];
      e2v = B0 * cf[2] + B1 * cf[5] + B2 * cf[8] + B3 * cf[11];
    } else {
      e0v = e_s[3 * id];
      e1v = e_s[3 * id + 1];
      e2v = e_s[3 * id + 2];
    }
    L0 += w * e0v; L1v += w * e1v; L2 += w * e2v;
    if (s == 0) { v0 = 1; }
    else { v1 = 1; }
    beta *= (1.0 - alpha);
    if (beta <= cutoff) break;
  }
  out[3 * r] = L0; out[3 * r + 1] = L1v; out[3 * r + 2] = L2;
  ids_out[2 * r] = v0 ? gmap[loc0 ? (n_shell + id0) : id0] : -1;
  ids_out[2 * r + 1] = v1 ? gmap[loc1 ? (n_shell + id1) : id1] : -1;
  valid_out[2 * r] = v0; valid_out[2 * r + 1] = v1;
  keep_out[r] = keep;
}

std::vector<torch::Tensor> shell_forward_dir(
    torch::Tensor o, torch::Tensor d,
    torch::Tensor cen_s, torch::Tensor sig2_s, torch::Tensor opac_s, torch::Tensor e_s,
    torch::Tensor lists, torch::Tensor counts,
    int64_t n_az, int64_t n_el, int64_t mode, int64_t block,
    torch::Tensor cen_n, torch::Tensor sig2_n, torch::Tensor opac_n, torch::Tensor e_n,
    torch::Tensor gmap, torch::Tensor bnd, double R, double B, double alpha_clamp,
    double cutoff, int64_t dbg,
    torch::Tensor dir_coef, torch::Tensor dir_axes, double dir_width)
{
  const int m = o.size(0);
  auto out = torch::zeros({m, 3}, o.options());
  auto ids = torch::full({m, 2}, -1, o.options().dtype(torch::kInt32));
  auto valid = torch::zeros({m, 2}, o.options().dtype(torch::kUInt8));
  auto keep = torch::zeros({m}, o.options().dtype(torch::kUInt8));
  auto fb = torch::zeros({m}, o.options().dtype(torch::kUInt8));
  if (m == 0) return {out, ids, valid, keep, fb};
  TORCH_CHECK(bnd.numel() == 14, "boundary tensor must have 14 entries");
  TORCH_CHECK(dir_coef.numel() == cen_n.size(0) * 4 * 3, "dir_coef shape");
  TORCH_CHECK(dir_axes.numel() == 6, "dir_axes shape");
  TORCH_CHECK(dir_width > 0.0, "dir_width");
  const int threads = (int)block;
  const int blocks = (m + threads - 1) / threads;
  shell_fwd_dir<<<blocks, threads>>>(
      o.data_ptr<double>(), d.data_ptr<double>(), m,
      cen_s.data_ptr<double>(), sig2_s.data_ptr<double>(),
      opac_s.data_ptr<double>(), e_s.data_ptr<double>(),
      lists.data_ptr<int>(), counts.data_ptr<int>(),
      (int)cen_s.size(0), (int)lists.size(1), (int)n_az, (int)n_el, (int)mode,
      cen_n.data_ptr<double>(), sig2_n.data_ptr<double>(),
      opac_n.data_ptr<double>(), e_n.data_ptr<double>(), (int)cen_n.size(0),
      gmap.data_ptr<int>(), bnd.data_ptr<double>(), R, B, alpha_clamp, cutoff, dbg,
      dir_coef.data_ptr<double>(), dir_axes.data_ptr<double>(), dir_width,
      out.data_ptr<double>(), ids.data_ptr<int>(), valid.data_ptr<unsigned char>(),
      keep.data_ptr<unsigned char>(), fb.data_ptr<unsigned char>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, ids, valid, keep, fb};
}

__global__ void zk(double* out, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) out[i] = 0.0; }

torch::Tensor debug_zero(torch::Tensor o) {
  const int m = o.size(0);
  auto out = torch::zeros({m, 3}, o.options());
  zk<<<(m + 127) / 128, 128>>>(out.data_ptr<double>(), m * 3);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}



// ---------------- §5.3.5 C4: analytic two-hit backward (fixed ids) ----------
// dL/do and dL/dd for the composition
//   L = m0 a0 e0 + alive * m1 * (1-a0) a1 e1,
// with q = |v|^2 - (v.d)^2/(d.d), density = exp(-q/(2 s2)), a = min(op*dens, clamp).
// The id/validity/boundary/alive flags are discrete and taken as constants, as
// in the PyTorch sparse backward.
struct Hit { double c[3]; double s2, op, e[3]; int is_local; unsigned char valid; };

__device__ __forceinline__ void load_hit(
    const int gi, const double* cen_s, const double* sig2_s, const double* opac_s,
    const double* e_s, const double* cen_n, const double* sig2_n, const double* opac_n,
    const double* e_n, const int n_shell, Hit& h) {
  h.valid = (gi >= 0) ? 1 : 0;
  if (!h.valid) return;
  const int is_local = (gi >= n_shell) ? 1 : 0;
  const int id = is_local ? (gi - n_shell) : gi;
  h.is_local = is_local;
  const double* cen = is_local ? cen_n : cen_s;
  const double* s2 = is_local ? sig2_n : sig2_s;
  const double* op = is_local ? opac_n : opac_s;
  const double* e = is_local ? e_n : e_s;
  for (int k = 0; k < 3; ++k) { h.c[k] = cen[3 * id + k]; h.e[k] = e[3 * id + k]; }
  h.s2 = s2[id];
  h.op = op[id];
}

__global__ void shell_backward_kernel(
    const double* __restrict__ o, const double* __restrict__ d, int n_rays,
    const int* __restrict__ ids, const unsigned char* __restrict__ valid,
    const unsigned char* __restrict__ keep, const double* __restrict__ grad_out,
    const double* __restrict__ cen_s, const double* __restrict__ sig2_s,
    const double* __restrict__ opac_s, const double* __restrict__ e_s, int n_shell,
    const double* __restrict__ cen_n, const double* __restrict__ sig2_n,
    const double* __restrict__ opac_n, const double* __restrict__ e_n, int n_near,
    double alpha_clamp, double cutoff,
    double* __restrict__ go, double* __restrict__ gd)
{
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_rays) return;
  const double ox = o[3 * r], oy = o[3 * r + 1], oz = o[3 * r + 2];
  const double dx = d[3 * r], dy = d[3 * r + 1], dz = d[3 * r + 2];
  const double a = dx * dx + dy * dy + dz * dz;
  double gx = 0, gy = 0, gz = 0, hx = 0, hy = 0, hz = 0;
  if (!(a > 0.0)) { go[3 * r] = 0; go[3 * r + 1] = 0; go[3 * r + 2] = 0;
                    gd[3 * r] = 0; gd[3 * r + 1] = 0; gd[3 * r + 2] = 0; return; }
  const double G0 = grad_out[3 * r], G1 = grad_out[3 * r + 1], G2 = grad_out[3 * r + 2];
  const unsigned char kp = keep[r];
  Hit h[2];
  for (int s = 0; s < 2; ++s) {
    const int gi = valid[2 * r + s] ? ids[2 * r + s] : -1;
    load_hit(gi, cen_s, sig2_s, opac_s, e_s, cen_n, sig2_n, opac_n, e_n, n_shell, h[s]);
  }
  double alpha[2] = {0, 0}, dens[2] = {0, 0}, tp[2] = {0, 0}, pv[2][3] = {{0,0,0},{0,0,0}};
  int mask[2] = {0, 0};
  for (int s = 0; s < 2; ++s) {
    if (!h[s].valid) continue;
    const double vx = ox - h[s].c[0], vy = oy - h[s].c[1], vz = oz - h[s].c[2];
    const double b = vx * dx + vy * dy + vz * dz;
    const double t = -b / a;
    const double px = vx + t * dx, py = vy + t * dy, pz = vz + t * dz;
    const double q = px * px + py * py + pz * pz;
    dens[s] = exp(-0.5 * q / h[s].s2);
    const double raw = h[s].op * dens[s];
    alpha[s] = fmin(raw, alpha_clamp);
    tp[s] = t;
    pv[s][0] = px; pv[s][1] = py; pv[s][2] = pz;
    mask[s] = (h[s].is_local && !kp) ? 0 : 1;
  }
  const unsigned char v0 = h[0].valid, v1 = h[1].valid;
  const double beta1 = 1.0 - (v0 ? alpha[0] : 0.0);
  const int alive = (v0 && v1 && (beta1 > cutoff)) ? 1 : 0;
  // dL/da0, dL/da1 with the cotangent summed over the channels
  double A0 = 0.0, A1 = 0.0;
  for (int c = 0; c < 3; ++c) {
    const double Gc = (c == 0) ? G0 : (c == 1 ? G1 : G2);
    A0 += Gc * (mask[0] * h[0].e[c] - alive * mask[1] * alpha[1] * h[1].e[c]);
    A1 += Gc * (alive * mask[1] * beta1 * h[1].e[c]);
  }
  const double A[2] = {A0, A1};
  for (int s = 0; s < 2; ++s) {
    if (!h[s].valid) continue;
    if (h[s].op * dens[s] >= alpha_clamp) continue;      // clamped: zero slope
    const double coef = -A[s] * h[s].op * dens[s] / h[s].s2;
    const double px = pv[s][0], py = pv[s][1], pz = pv[s][2];
    gx += coef * px; gy += coef * py; gz += coef * pz;
    hx += coef * tp[s] * px; hy += coef * tp[s] * py; hz += coef * tp[s] * pz;
  }
  go[3 * r] = gx; go[3 * r + 1] = gy; go[3 * r + 2] = gz;
  gd[3 * r] = hx; gd[3 * r + 1] = hy; gd[3 * r + 2] = hz;
}

std::vector<torch::Tensor> shell_backward(
    torch::Tensor o, torch::Tensor d,
    torch::Tensor ids, torch::Tensor valid, torch::Tensor keep, torch::Tensor grad_out,
    torch::Tensor cen_s, torch::Tensor sig2_s, torch::Tensor opac_s, torch::Tensor e_s,
    torch::Tensor cen_n, torch::Tensor sig2_n, torch::Tensor opac_n, torch::Tensor e_n,
    double alpha_clamp, double cutoff, int64_t block)
{
  const int m = o.size(0);
  auto go = torch::zeros({m, 3}, o.options());
  auto gd = torch::zeros({m, 3}, o.options());
  if (m == 0) return {go, gd};
  const int threads = (int)block;
  const int blocks = (m + threads - 1) / threads;
  shell_backward_kernel<<<blocks, threads>>>(
      o.data_ptr<double>(), d.data_ptr<double>(), m,
      ids.data_ptr<int>(), valid.data_ptr<unsigned char>(), keep.data_ptr<unsigned char>(),
      grad_out.data_ptr<double>(),
      cen_s.data_ptr<double>(), sig2_s.data_ptr<double>(), opac_s.data_ptr<double>(),
      e_s.data_ptr<double>(), (int)cen_s.size(0),
      cen_n.data_ptr<double>(), sig2_n.data_ptr<double>(), opac_n.data_ptr<double>(),
      e_n.data_ptr<double>(), (int)cen_n.size(0),
      alpha_clamp, cutoff, go.data_ptr<double>(), gd.data_ptr<double>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {go, gd};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mm) {
  mm.def("shell_forward", &shell_forward, "shell-indexed fused forward");
  mm.def("shell_forward_dir", &shell_forward_dir,
         "shell-indexed fused forward with near-row direction model");
  mm.def("debug_zero", &debug_zero, "debug: zero kernel");
  mm.def("shell_backward", &shell_backward, "analytic two-hit backward");
}
