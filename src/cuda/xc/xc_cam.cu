/// @file cuda/xc/xc_cam.cu
/// @brief Fused spin CAM-B3LYP energy density and first derivatives.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/xc/xc_cam.cuh"
#include "atomiverse/electronic/vwn5_endpoint.h"
#include <cfloat>
#include <climits>

namespace ATV::cuda::xc {
namespace {
using cpu::xc::RshExchangeParams;
using electronic::internal::kSpinDensityFloor;

struct Exchange {
    double energy, rho, sigma;
};

// Combine B88 and ITYH before writing any spin channel. The derivative
// multiplier G = A + a A'/2 starts at a^-4, so form it independently.
__device__ Exchange exchange(double r, double sigma, RshExchangeParams cam) {
    if (r <= kSpinDensityFloor)
        return {};
    constexpr double beta = 0.0042, c = 0.9305257363491000;
    const double root = cbrt(r), r43 = r * root;
    const double x = sqrt(sigma) / r43;
    const double h = asinh(x);
    const double d = 1 + 6 * beta * x * h;
    const double f = c + beta * x * x / d;
    const double slope =
        beta * (2 + 6 * beta * x * (h - x / sqrt(1 + x * x))) / (d * d);
    const double e = -r43 * f;
    const double a = cam.mu * sqrt(-e / (18 * units::pi)) / r;
    const double u = a * a;
    double attenuation, g;
    if (a >= 1.35) {
        constexpr double coeff[] = {
            1. / 36,          -1. / 960,           1. / 26880,
            -1. / 829440,     1. / 28385280,       -1. / 1073479680,
            1. / 44590694400, -1. / 2021444812800, 1. / 99407521382400};
        const double q = 1 / u;
        double p = coeff[8], dp = 0;
#pragma unroll
        for (int j = 7; j >= 0; --j) {
            dp = p + q * dp;
            p = coeff[j] + q * p;
        }
        attenuation = q * p;
        g = -q * q * dp;
    } else {
        const double m = expm1(-0.25 / u);
        const double erf_part = a * sqrt(units::pi) * erf(0.5 / a);
        attenuation =
            1 - (8. / 3) * (erf_part + 2 * u * ((1 - 2 * u) * m - 0.5));
        g = 1 - 4 * erf_part + (8. / 3) * u * (3 + (12 * u - 3) * m);
    }
    const double full = 1 - cam.alpha - cam.beta;
    const double weight = full + cam.beta * g;
    return {e * (full + cam.beta * attenuation),
            -weight * (4. / 3) * root * (f - x * x * slope)
                - 2 * cam.beta * (g - attenuation) * e / r,
            -weight * slope / (2 * r43)};
}

// LYP diagonal coefficient after factoring out n^(-8/3). Differentiate
// along x = 2 rho_s/n increasing, y = 2 - x decreasing, at fixed n.
struct Diagonal {
    double value, spin, delta;
};
__device__ Diagonal diagonal(double x, double y, double delta) {
    const double X = fmax(x, DBL_EPSILON), Y = fmax(y, DBL_EPSILON);
    const double w = x * y;
    const double k = (45 - delta) / 72 + (delta - 11) * X / 72;
    const double v = w * k - 2. / 3 + Y * Y / 4;
    const double dv = (y - x) * k
                      + (x > DBL_EPSILON ? w * (delta - 11) / 72 : 0)
                      - (y > DBL_EPSILON ? Y / 2 : 0);
    // Preserve libxc's floored numerator even when the denominator is smaller.
    const double ratio = X / x;
    const double scale = ratio * ratio * cbrt(ratio * ratio);
    return {scale * v, scale * (dv - (x <= DBL_EPSILON ? (8. / 3) * v / x : 0)),
            scale * w * (X - 1) / 72};
}

__device__ cpu::xc::XCOutput point(double a, double b, double aa, double ab,
                                   double bb, RshExchangeParams cam) {
    const double rho = a + b;
    if (rho < electronic::internal::kXcVacuumDensity)
        return {};
    const double limit = 0.5 * (fmax(aa, 0.) + fmax(bb, 0.));
    ab = fmin(limit, fmax(-limit, ab));
    aa = fmax(aa, 1e-40);
    bb = fmax(bb, 1e-40);
    const auto ea = exchange(a, aa, cam), eb = exchange(b, bb, cam);
    double va, vb;
    const double vwn =
        electronic::internal::VwnSpin::correlation<false>(a, b, va, vb);

    const double ra = fmax(a, kSpinDensityFloor),
                 rb = fmax(b, kSpinDensityFloor);
    const double n = ra + rb, t = 1 / cbrt(n);
    const double x = 2 * ra / n, y = 2 * rb / n, w = x * y;
    const double inv = 1 / (1 + 0.349 * t), delta = t * (0.2533 + 0.349 * inv);
    const double pref = 0.81 * 0.04918 * inv, damp = 0.132 * exp(-0.2533 * t);
    const double grad = t * t / (n * n), sum = aa + 2 * ab + bb;
    const double common = 2. / 3 - w * (47 - 7 * delta) / 72;
    const auto da = diagonal(x, y, delta), db = diagonal(y, x, delta);
    const double gradient =
        grad * (sum * common + aa * da.value + bb * db.value);
    const double X = fmax(x, DBL_EPSILON), Y = fmax(y, DBL_EPSILON);
    const double px = X * cbrt(X * X), py = Y * cbrt(Y * Y);
    constexpr double kinetic = 1.4356170000940957; // 3(3 pi^2)^(2/3)/20
    const double power = kinetic * (X * px + Y * py);
    const double lyp = pref * (damp * (gradient - w * power) - w);
    // Independent derivatives d epsilon/dx and d epsilon/d log(n).
    const double d_power =
        kinetic * (8. / 3)
        * ((x > DBL_EPSILON ? px : 0) - (y > DBL_EPSILON ? py : 0));
    const double d_gradient =
        grad
        * (aa * da.spin - bb * db.spin - sum * (y - x) * (47 - 7 * delta) / 72);
    const double spin =
        pref * (damp * (d_gradient - (y - x) * power - w * d_power) - (y - x));
    const double d_delta = -t * (0.2533 + 0.349 * inv * inv) / 3;
    const double radial =
        grad * d_delta * (sum * 7 * w / 72 + aa * da.delta + bb * db.delta)
        - (8. / 3) * gradient;
    const double local =
        lyp * (1 + (1 - inv) / 3)
        + pref * damp * (radial + 0.2533 * t * (gradient - w * power) / 3);
    const double flux = n * pref * damp * grad;
    return {rho * ((ea.energy + eb.energy) / n + 0.19 * vwn + lyp),
            ea.rho + 0.19 * va + local + y * spin,
            eb.rho + 0.19 * vb + local - x * spin,
            ea.sigma + flux * (common + da.value),
            2 * flux * common,
            eb.sigma + flux * (common + db.value)};
}

__global__ void cam_kernel(const double* a, const double* b, const double* aa,
                           const double* ab, const double* bb, double* energy,
                           double* va, double* vb, double* saa, double* sab,
                           double* sbb, int n, RshExchangeParams cam) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const auto v = point(a[i], b[i], aa[i], ab[i], bb[i], cam);
    energy[i] = v.energy_density;
    va[i] = v.vrho_alpha;
    vb[i] = v.vrho_beta;
    saa[i] = v.vsigma_aa;
    sab[i] = v.vsigma_ab;
    sbb[i] = v.vsigma_bb;
}
} // namespace

void xc_cam_grid(const electronic::XcBatch& in, const electronic::XcOutput& out,
                 cudaStream_t stream) {
    const auto n = in.rho_alpha.size();
    if (n > INT_MAX - kDefaultBlock + 1 || in.rho_beta.size() != n
        || in.sigma_aa.size() != n || in.sigma_ab.size() != n
        || in.sigma_bb.size() != n || out.energy_density.size() != n
        || out.vrho_alpha.size() != n || out.vrho_beta.size() != n
        || out.vsigma_aa.size() != n || out.vsigma_ab.size() != n
        || out.vsigma_bb.size() != n)
        throw std::invalid_argument(
            "xc_cam_grid requires equal, int-indexable device spans");
    if (!n)
        return;
    const auto cam = cpu::xc::rsh_exchange_params(cpu::xc::XCType::CAMB3LYP);
    cam_kernel<<<grid_size(static_cast<int>(n)), kDefaultBlock, 0, stream>>>(
        in.rho_alpha.data(), in.rho_beta.data(), in.sigma_aa.data(),
        in.sigma_ab.data(), in.sigma_bb.data(), out.energy_density.data(),
        out.vrho_alpha.data(), out.vrho_beta.data(), out.vsigma_aa.data(),
        out.vsigma_ab.data(), out.vsigma_bb.data(), static_cast<int>(n), cam);
}
} // namespace ATV::cuda::xc
