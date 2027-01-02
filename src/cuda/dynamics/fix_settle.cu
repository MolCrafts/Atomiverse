/// @file src/cuda/dynamics/fix_settle.cu
/// @brief Analytic SETTLE on the GPU — the arithmetic of
///        `src/cpu/dynamics/fix_settle.cpp`, one thread per water.
///
/// Ref: S. Miyamoto and P. A. Kollman, J. Comput. Chem. 13, 952 (1992),
/// Appendix (positions) and §II.B (velocities).

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/dynamics/fix_settle.cuh"

#include <algorithm>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"

#include "projection_fault.cuh"

namespace ATV::cuda::md
{

struct FixSettle::State
{
    int n_waters = 0;
    int warp_size = cuda::kDefaultBlock;
    std::vector<bool> members;
    int3* rows = nullptr;   ///< (O, H1, H2) rows per water [device].
    void* ref = nullptr;    ///< 6 per water: reference O–H vectors [Å], `TwoFloat` or `mixed_t`.
    bool two_float = false; ///< The kernels compute in `TwoFloat`.
};

namespace
{

constexpr mixed_t kVelocityEpsilon = std::numeric_limits<mixed_t>::epsilon();
constexpr mixed_t kSmallest = std::numeric_limits<mixed_t>::min();

/// FP32 bound on the projected relative velocity after the SETTLE velocity
/// solve, in units of epsilon times the lab-velocity scale (see the residual
/// check in the kernel). Rounding budget per constraint: 1 for the vnew store,
/// 1 for the relative difference, 3 for the 3-term projection dot, and about
/// 8 for the Cramer solve (cofactor, determinant, numerator and inv_det
/// products) plus the dv accumulation over the two adjacent constraints on a
/// well-conditioned rigid water. That is 13 roundings, rounded up to 16.
constexpr mixed_t kVelocityRoundoff = 16 * kVelocityEpsilon;

template <class Real>
using V3 = Vector3<Real>;

/// False (and `out` untouched) for a zero vector: the body frame is undefined.
template <class Real>
__device__ __forceinline__ bool normalized(const V3<Real>& v, V3<Real>& out)
{
    const Real n2 = dot(v, v);
    if (!(n2 > static_cast<Real>(0)))
        return false;
    if constexpr (std::is_same_v<Real, TwoFloat>)
    {
        const Real inverse = two_float::inverse_sqrt(n2);
        out = {v.x * inverse, v.y * inverse, v.z * inverse};
    }
    else
    {
        const Real n = sqrt(n2);
        out = {v.x / n, v.y / n, v.z / n};
    }
    return true;
}

template <class Real>
__device__ __forceinline__ Real safe_sqrt(Real v)
{
    return sqrt(v > static_cast<Real>(0) ? v : static_cast<Real>(0));
}

struct Positions
{
    pos_t *x, *y, *z, *xc, *yc, *zc;
    template <class Real>
    __device__ __forceinline__ V3<Real> load(int i) const
    {
        return {load_position<Real>(x, xc, i), load_position<Real>(y, yc, i), load_position<Real>(z, zc, i)};
    }
    template <class Real>
    __device__ __forceinline__ void store(int i, const V3<Real>& p) const
    {
        store_position(x, xc, i, p.x);
        store_position(y, yc, i, p.y);
        store_position(z, zc, i, p.z);
    }
};

/// The vector from stored site `b` to stored site `a`, in the nearest image.
template <class Real, class Cell>
__device__ __forceinline__ V3<Real> separation(const V3<Real>& a, const V3<Real>& b, const Cell& cell)
{
    V3<Real> r{};
    if constexpr (std::is_same_v<Real, TwoFloat>)
        r = {two_float::difference(a.x, b.x), two_float::difference(a.y, b.y), two_float::difference(a.z, b.z)};
    else
        r = {a.x - b.x, a.y - b.y, a.z - b.z};
    cell.min_image(r.x, r.y, r.z);
    return r;
}

// The kernels below are one algorithm in `Real`: `mixed_t`, or `TwoFloat`
// in the mixed mode on a device with slow FP64. The velocity columns are
// `mixed_t` in both.

template <class Real>
__global__ void settle_snapshot(Positions pos, const int3* __restrict__ rows, Real* __restrict__ ref, int n_waters,
                                cuda::Box box, const ForceFault* fault)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_waters || state_frozen(fault))
        return;
    const auto cell = box.current().as<Real>();
    const int3 w = rows[k];
    const auto o = pos.load<Real>(w.x);
    const auto h1 = separation(pos.load<Real>(w.y), o, cell);
    const auto h2 = separation(pos.load<Real>(w.z), o, cell);
    Real* r = ref + 6 * k;
    r[0] = h1.x;
    r[1] = h1.y;
    r[2] = h1.z;
    r[3] = h2.x;
    r[4] = h2.y;
    r[5] = h2.z;
}

template <class Real>
__global__ void settle_positions(Positions pos, mixed_t* __restrict__ vx, mixed_t* __restrict__ vy,
                                 mixed_t* __restrict__ vz, mixed_t inverse_dt, const mixed_t* __restrict__ mass,
                                 const int3* __restrict__ rows, const Real* __restrict__ ref, int n_waters,
                                 mixed_t distance_oh, mixed_t distance_hh, cuda::Box box, ForceFault* fault)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_waters || projection_frozen(fault))
        return;
    const auto cell = box.current().as<Real>();
    const int3 w = rows[k];
    const int o = w.x;
    const int a = w.y;
    const int b = w.z;
    const Real inv_dt(inverse_dt);
    const Real d_oh(distance_oh);
    const Real d_hh(distance_hh);
    const Real zero(0);
    const Real one(1);
    // Canonical triangle in its centre-of-mass frame (eq. A1).
    const Real rc = static_cast<Real>(0.5) * d_hh;
    const Real height = sqrt(d_oh * d_oh - rc * rc);
    const Real m_o(mass[o]);
    const Real m_h(mass[a]);
    const Real m_total = m_o + static_cast<Real>(2) * m_h;
    const Real ra = static_cast<Real>(2) * m_h * height / m_total;
    const Real rb = height - ra;

    const auto o1 = pos.load<Real>(o);
    const auto pa = pos.load<Real>(a);
    const auto pb = pos.load<Real>(b);
    const auto oa = separation(pa, o1, cell);
    const auto ob = separation(pb, o1, cell);

    // Centre relative to oxygen so the impulse never subtracts lab coordinates.
    const Real scale = -m_h / m_total;
    const V3<Real> a1{scale * (oa.x + ob.x), scale * (oa.y + ob.y), scale * (oa.z + ob.z)};
    const V3<Real> b1{a1.x + oa.x, a1.y + oa.y, a1.z + oa.z};
    const V3<Real> c1{a1.x + ob.x, a1.y + ob.y, a1.z + ob.z};

    const Real* r = ref + 6 * k;
    const V3<Real> b0{r[0], r[1], r[2]};
    const V3<Real> c0{r[3], r[4], r[5]};

    V3<Real> ez{};
    V3<Real> ex{};
    if (!normalized(cross(b0, c0), ez) || !normalized(cross(a1, ez), ex))
    {
        raise_force_fault(fault, ForceFault::kConstraint, o);
        return;
    }
    const V3<Real> ey = cross(ez, ex);

    const Real xb0d = dot(b0, ex);
    const Real yb0d = dot(b0, ey);
    const Real xc0d = dot(c0, ex);
    const Real yc0d = dot(c0, ey);
    const Real za1d = dot(a1, ez);
    const Real xb1d = dot(b1, ex);
    const Real yb1d = dot(b1, ey);
    const Real zb1d = dot(b1, ez);
    const Real xc1d = dot(c1, ex);
    const Real yc1d = dot(c1, ey);
    const Real zc1d = dot(c1, ez);

    // φ about x′ and ψ about y′ (eq. A6/A7).
    const Real sinphi = za1d / ra;
    const Real cosphi = safe_sqrt(one - sinphi * sinphi);
    if (!(cosphi > zero))
    { // oxygen left the plane
        raise_force_fault(fault, ForceFault::kConstraint, o);
        return;
    }
    const Real sinpsi = (zb1d - zc1d) / (static_cast<Real>(2) * rc * cosphi);
    const Real cospsi = safe_sqrt(one - sinpsi * sinpsi);

    const Real ya2d = ra * cosphi;
    const Real xb2d = -rc * cospsi;
    const Real t1 = -rb * cosphi;
    const Real t2 = rc * sinpsi * sinphi;
    const Real yb2d = t1 - t2;
    const Real yc2d = t1 + t2;

    // θ about z′ (eq. A11), fixed by the reference orientation.
    const Real alpha = xb2d * (xb0d - xc0d) + yb0d * yb2d + yc0d * yc2d;
    const Real beta = xb2d * (yc0d - yb0d) + xb0d * yb2d + xc0d * yc2d;
    const Real gamma = xb0d * yb1d - xb1d * yb0d + xc0d * yc1d - xc1d * yc0d;
    const Real al2be2 = alpha * alpha + beta * beta;
    if (!(al2be2 > zero))
    { // degenerate reference triangle
        raise_force_fault(fault, ForceFault::kConstraint, o);
        return;
    }
    const Real sinthe = (alpha * gamma - beta * safe_sqrt(al2be2 - gamma * gamma)) / al2be2;
    const Real costhe = safe_sqrt(one - sinthe * sinthe);

    // Constrained positions in the body frame (eq. A12).
    const Real xa3d = -ya2d * sinthe;
    const Real ya3d = ya2d * costhe;
    const Real xb3d = xb2d * costhe - yb2d * sinthe;
    const Real yb3d = xb2d * sinthe + yb2d * costhe;
    const Real xc3d = -xb2d * costhe - yc2d * sinthe;
    const Real yc3d = -xb2d * sinthe + yc2d * costhe;

    // Compute the displacement in the unwrapped COM frame, then apply it
    // to the original image. Only the in-plane impulse belongs in the
    // half-step velocity. Normal roundoff would survive final projection.
    auto place = [&](Real xd, Real yd, Real zd, V3<Real> predicted, V3<Real> original, int row) {
        const V3<Real> d{ex.x * xd + ey.x * yd + ez.x * zd - predicted.x,
                         ex.y * xd + ey.y * yd + ez.y * zd - predicted.y,
                         ex.z * xd + ey.z * yd + ez.z * zd - predicted.z};
        pos.store(row, V3<Real>{original.x + d.x, original.y + d.y, original.z + d.z});
        const Real out = dot(ez, d);
        vx[row] += static_cast<mixed_t>((d.x - out * ez.x) * inv_dt);
        vy[row] += static_cast<mixed_t>((d.y - out * ez.y) * inv_dt);
        vz[row] += static_cast<mixed_t>((d.z - out * ez.z) * inv_dt);
    };
    place(xa3d, ya3d, za1d, a1, o1, o);
    place(xb3d, yb3d, zb1d, b1, pa, a);
    place(xc3d, yc3d, zc1d, c1, pb, b);
}

/// @brief Remove the relative velocities along the bonds of water `w`.
///
/// The rounding left along a bond grows with the velocity that was removed,
/// not with the one that stays. `TwoFloat` has 48 bits, so a pair that hardly
/// moves after the solve can miss the residual limit although the molecule is
/// correct. It therefore never judges a molecule.
/// @return False if `TwoFloat` did not resolve the solution. Nothing is
///         written then, and the caller solves again in `mixed_t`, which
///         always returns true and alone raises a fault.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one thread solves one water from start to end.
template <class Real>
__device__ __forceinline__ bool project_velocities(const Positions& pos, mixed_t* __restrict__ vx,
                                                   mixed_t* __restrict__ vy, mixed_t* __restrict__ vz,
                                                   const mixed_t* __restrict__ mass, int3 w, mixed_t resolution,
                                                   const cuda::Box& box, ForceFault* fault)
{
    constexpr bool kProposes = std::is_same_v<Real, TwoFloat>;
    const auto cell = box.as<Real>();
    const int atom[3] = {w.x, w.y, w.z};
    // Constraints as (plus, minus) local indices: O–H1, O–H2, H1–H2.
    constexpr int pc[3] = {0, 0, 1};
    constexpr int qc[3] = {1, 2, 2};
    Real inv_m[3];
    V3<Real> p[3];
#pragma unroll
    for (int a = 0; a < 3; ++a)
    {
        inv_m[a] = two_float::reciprocal(static_cast<Real>(mass[atom[a]]));
        p[a] = pos.load<Real>(atom[a]);
    }
    V3<Real> e[3];
    Real v[3];
#pragma unroll
    for (int c = 0; c < 3; ++c)
    {
        const int i = atom[pc[c]];
        const int j = atom[qc[c]];
        const auto r = separation(p[pc[c]], p[qc[c]], cell);
        const Real inv_r = two_float::inverse_sqrt(dot(r, r));
        e[c] = {r.x * inv_r, r.y * inv_r, r.z * inv_r};
        v[c] = dot(e[c], V3<Real>{static_cast<Real>(vx[i] - vx[j]), static_cast<Real>(vy[i] - vy[j]),
                                  static_cast<Real>(vz[i] - vz[j])});
    }
    // e_c . e_d over the mass of the shared site. The two O–H bonds start at
    // their shared site, the H–H bond starts where the first one ends.
    const Real a00 = dot(e[0], e[0]) * (inv_m[0] + inv_m[1]);
    const Real a11 = dot(e[1], e[1]) * (inv_m[0] + inv_m[2]);
    const Real a22 = dot(e[2], e[2]) * (inv_m[1] + inv_m[2]);
    const Real a01 = dot(e[0], e[1]) * inv_m[0];
    const Real a02 = -(dot(e[0], e[2]) * inv_m[1]);
    const Real a12 = dot(e[1], e[2]) * inv_m[2];
    // Cramer on the symmetric positive-definite 3×3.
    const Real c00 = a11 * a22 - a12 * a12;
    const Real c01 = a12 * a02 - a01 * a22;
    const Real c02 = a01 * a12 - a11 * a02;
    const Real det = a00 * c00 + a01 * c01 + a02 * c02;
    if (!(fabs(det) > static_cast<Real>(1e-14) * a00 * a11 * a22))
    {
        if constexpr (!kProposes)
            raise_force_fault(fault, ForceFault::kConstraint, atom[0]);
        return !kProposes;
    }
    const Real inv_det = two_float::reciprocal(det);
    const Real c11 = a00 * a22 - a02 * a02;
    const Real c12 = a02 * a01 - a00 * a12;
    const Real c22 = a00 * a11 - a01 * a01;
    const Real tau[3] = {-((v[0] * c00 + v[1] * c01 + v[2] * c02) * inv_det),
                         -((v[0] * c01 + v[1] * c11 + v[2] * c12) * inv_det),
                         -((v[0] * c02 + v[1] * c12 + v[2] * c22) * inv_det)};
    Real dv[3][3];
    const auto impulse = [&](int d, Real e0, Real e1, Real e2) {
        const Real j0 = tau[0] * e0;
        const Real j1 = tau[1] * e1;
        const Real j2 = tau[2] * e2;
        dv[0][d] = (j0 + j1) * inv_m[0];
        dv[1][d] = (j2 - j0) * inv_m[1];
        dv[2][d] = -((j1 + j2) * inv_m[2]);
    };
    impulse(0, e[0].x, e[1].x, e[2].x);
    impulse(1, e[0].y, e[1].y, e[2].y);
    impulse(2, e[0].z, e[1].z, e[2].z);
    mixed_t vnew[3][3];
    for (int a = 0; a < 3; ++a)
    {
        const int r = atom[a];
        vnew[a][0] = vx[r] + static_cast<mixed_t>(dv[a][0]);
        vnew[a][1] = vy[r] + static_cast<mixed_t>(dv[a][1]);
        vnew[a][2] = vz[r] + static_cast<mixed_t>(dv[a][2]);
    }
    // Relative velocities as they will be stored, rounding included.
    V3<Real> relative[3];
    const auto compare = [&](int c) {
        const int i = pc[c];
        const int j = qc[c];
        relative[c] = {static_cast<Real>(vnew[i][0] - vnew[j][0]), static_cast<Real>(vnew[i][1] - vnew[j][1]),
                       static_cast<Real>(vnew[i][2] - vnew[j][2])};
    };
#pragma unroll
    for (int c = 0; c < 3; ++c)
        compare(c);
    const auto store_velocities = [&] {
        for (int a = 0; a < 3; ++a)
        {
            vx[atom[a]] = vnew[a][0];
            vy[atom[a]] = vnew[a][1];
            vz[atom[a]] = vnew[a][2];
        }
    };
    if constexpr (kProposes)
    {
        // The limits of the FP64 solve below, in FP32 and rounded down, so
        // what passes here passes there. Coincident sites, a lost square and
        // NaN fail.
        bool resolved = true;
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            const auto& u = relative[c];
            const float speed = sqrtf(u.x.hi * u.x.hi + u.y.hi * u.y.hi + u.z.hi * u.z.hi) * (1.F - 0x1p-20F);
            resolved &= speed > static_cast<float>(resolution) && fabsf(dot(e[c], u).hi) < 1e-8F * speed;
        }
        if (resolved)
            store_velocities();
        return resolved;
    }
    else
    {
        // A vanishing pair difference has no reliable direction. Reconstruct
        // coincident sites together even when the third site is still rotating.
        bool coincident[3];
#pragma unroll
        for (int c = 0; c < 3; ++c)
            coincident[c] = dot(relative[c], relative[c]) <= resolution * resolution;
        if (coincident[0] || coincident[1] || coincident[2])
        {
            // When two sites move together, the third site's relative velocity
            // must be normal to both incident bonds. The impulses are in-plane,
            // so take the normal component before the solve.
            mixed_t n[3] = {};
            mixed_t speed = 0;
            if (!(coincident[0] && coincident[1]))
            {
                V3<mixed_t> normal{};
                if (!normalized(cross(e[0], e[1]), normal))
                {
                    raise_force_fault(fault, ForceFault::kConstraint, atom[0]);
                    return true;
                }
                n[0] = normal.x;
                n[1] = normal.y;
                n[2] = normal.z;
                auto from_oxygen = [&](int h) {
                    return V3<mixed_t>{vx[w.x] - vx[h], vy[w.x] - vy[h], vz[w.x] - vz[h]};
                };
                if (coincident[2])
                {
                    speed = static_cast<mixed_t>(0.5) * (dot(normal, from_oxygen(w.y)) + dot(normal, from_oxygen(w.z)));
                }
                else
                {
                    speed = dot(normal, from_oxygen(coincident[0] ? w.z : w.y));
                }
                // As on CPU, round the speed once along the component most
                // exposed to rounding when the drift is added back.
                const mixed_t drift[3] = {vx[w.x], vy[w.x], vz[w.x]};
                int axis = 0;
                for (int d = 1; d < 3; ++d)
                {
                    if (fabs(drift[d] * n[d]) > fabs(drift[axis] * n[axis]))
                        axis = d;
                }
                if (n[axis] != 0)
                {
                    const mixed_t h = drift[axis] - speed * n[axis];
                    const mixed_t rounded = (drift[axis] - h) / n[axis];
                    if (fabs(rounded - speed) <= kVelocityEpsilon * fabs(drift[axis]))
                        speed = rounded;
                }
            }
            // Recover the shared translation from the original momentum.
            const mixed_t ma = mass[w.y];
            const mixed_t mb = mass[w.z];
            const mixed_t total = mass[w.x] + ma + mb;
            auto store = [&](const mixed_t* column, int d) {
                const mixed_t va = column[w.x] - column[w.y];
                const mixed_t vb = column[w.x] - column[w.z];
                const mixed_t delta = speed * n[d];
                const mixed_t ta = coincident[0] && !coincident[2] ? 0 : delta;
                const mixed_t tb = coincident[1] && !coincident[2] ? 0 : delta;
                const mixed_t oxygen = column[w.x] + (ma * (ta - va) + mb * (tb - vb)) / total;
                vnew[0][d] = oxygen;
                vnew[1][d] = oxygen - ta;
                vnew[2][d] = oxygen - tb;
            };
            store(vx, 0);
            store(vy, 1);
            store(vz, 2);
#pragma unroll
            for (int c = 0; c < 3; ++c)
                compare(c);
        }
        store_velocities();
        // The solve is exact up to round-off; a residual above it is a
        // corrupted (NaN / degenerate) molecule, never an approximation.
        bool bad = false;
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            const auto& u = relative[c];
            const Real along = dot(e[c], u);
            if constexpr (std::is_same_v<Real, float>)
            {
                // FP32 cannot reach a relative 1e-8 threshold. Adding the
                // projection to either lab velocity rounds at its absolute scale,
                // even when the relative velocity nearly vanishes, so the bound
                // is kVelocityRoundoff times that scale.
                const float direction[3] = {e[c].x, e[c].y, e[c].z};
                mixed_t scale = 0;
                for (int d = 0; d < 3; ++d)
                {
                    scale += fabs(direction[d]) *
                             (fabs(vnew[pc[c]][d]) + fabs(vnew[qc[c]][d]) + fabs(dv[pc[c]][d]) + fabs(dv[qc[c]][d]));
                }
                // Negated comparison: a NaN along or an inf bound counts as bad.
                bad |= !(fabs(along) <= kVelocityRoundoff * scale) || !isfinite(scale);
            }
            else
            {
                const mixed_t r = fabs(along) / sqrt(dot(u, u) + kSmallest);
                bad |= !(r < static_cast<mixed_t>(1e-8));
            }
        }
        if (bad)
            raise_force_fault(fault, ForceFault::kConstraint, atom[0]);
        return true;
    }
}

template <class Real>
__global__ void settle_velocities(Positions pos, mixed_t* __restrict__ vx, mixed_t* __restrict__ vy,
                                  mixed_t* __restrict__ vz, const mixed_t* __restrict__ mass,
                                  const int3* __restrict__ rows, int n_waters, mixed_t resolution, cuda::Box box,
                                  ForceFault* fault)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_waters || projection_frozen(fault))
        return;
    box = box.current();
    const bool solved = project_velocities<Real>(pos, vx, vy, vz, mass, rows[k], resolution, box, fault);
    if constexpr (std::is_same_v<Real, TwoFloat>)
    {
        if (!solved)
            project_velocities<mixed_t>(pos, vx, vy, vz, mass, rows[k], resolution, box, fault);
    }
}

} // namespace

FixSettle::FixSettle(double dt, double d_oh, double d_hh) : d_oh_(d_oh), d_hh_(d_hh), state_(std::make_unique<State>())
{
    FixSettle::set_timestep(dt);
    if (!(d_oh > 0.0) || !(d_hh > 0.0))
        throw std::invalid_argument("cuda::md::FixSettle: distances must be > 0");
    if (d_hh >= 2.0 * d_oh)
        throw std::invalid_argument("cuda::md::FixSettle: triangle inequality violated");
}

FixSettle::~FixSettle() = default;
FixSettle::FixSettle(FixSettle&&) noexcept = default;
FixSettle& FixSettle::operator=(FixSettle&&) noexcept = default;

void FixSettle::set_timestep(double dt)
{
    if (!std::isfinite(dt) || dt <= 0.0)
        throw std::invalid_argument("cuda::md::FixSettle: timestep must be finite and positive");
    dt_ = dt;
}

void FixSettle::add_water(TagInt tag_O, TagInt tag_H1, TagInt tag_H2)
{
    if (tag_O == tag_H1 || tag_O == tag_H2 || tag_H1 == tag_H2)
        throw std::invalid_argument("cuda::md::FixSettle: water tags must be distinct");
    waters_.push_back({tag_O, tag_H1, tag_H2});
}

void FixSettle::count_constraints_by_type(const cpu::Frame& frame, std::vector<BigInt>& by_type) const
{
    std::unordered_set<TagInt> oxygens;
    oxygens.reserve(waters_.size());
    for (const Water& w : waters_)
        oxygens.insert(w.o);
    const auto tag = frame.span(kAtom_tag);
    const auto type = frame.span(kAtom_type);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if (oxygens.contains(tag[i]))
            cpu::tally_constraints(by_type, static_cast<int>(type[i]), 3);
    }
}

void FixSettle::build(const BuildContext& ctx)
{
    if (waters_.empty())
        throw std::runtime_error("cuda::md::FixSettle: no waters registered");
    const cuda::Frame& f = ctx.frame;
    if (f.n_ghost() != 0 || f.n_local() != f.n_atoms())
        throw std::runtime_error("cuda::md::FixSettle: single-GPU frames only (no halo rows)");
    // Waters are solved concurrently; an atom in two of them would be
    // written by two threads and constrained twice.
    {
        std::unordered_set<TagInt> seen;
        seen.reserve(3 * waters_.size());
        for (const auto& w : waters_)
        {
            for (const TagInt t : {w.o, w.h1, w.h2})
            {
                if (!seen.insert(t).second)
                {
                    throw std::invalid_argument("cuda::md::FixSettle: atom tag " +
                                                std::to_string(static_cast<long long>(t)) +
                                                " belongs to more than one water");
                }
            }
        }
    }
    const int n = f.n_atoms();
    std::vector<std::int64_t> tag(static_cast<std::size_t>(n));
    std::vector<mixed_t> mass(static_cast<std::size_t>(n));
    ATV_CUDA_CHECK(cudaMemcpy(tag.data(), f.atoms.tag, n * sizeof(std::int64_t), cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(mass.data(), f.atoms.mass, n * sizeof(mixed_t), cudaMemcpyDeviceToHost));
    std::unordered_map<std::int64_t, int> row_of;
    row_of.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        row_of.emplace(tag[static_cast<std::size_t>(i)], i);
    std::vector<int3> rows;
    rows.reserve(waters_.size());
    std::vector<double> row_masses;
    row_masses.reserve(2 * waters_.size());
    for (const auto& w : waters_)
    {
        const auto io = row_of.find(w.o);
        const auto ia = row_of.find(w.h1);
        const auto ib = row_of.find(w.h2);
        if (io == row_of.end() || ia == row_of.end() || ib == row_of.end())
        {
            throw std::runtime_error("cuda::md::FixSettle: water (" + std::to_string(static_cast<long long>(w.o)) +
                                     ", " + std::to_string(static_cast<long long>(w.h1)) + ", " +
                                     std::to_string(static_cast<long long>(w.h2)) +
                                     ") names a tag no row of this frame carries");
        }
        const double ma = mass[static_cast<std::size_t>(ia->second)];
        const double mb = mass[static_cast<std::size_t>(ib->second)];
        if (!(ma > 0.0) || !(mass[static_cast<std::size_t>(io->second)] > 0.0))
            throw std::runtime_error("cuda::md::FixSettle: water masses must be > 0");
        if (std::fabs(ma - mb) > 1e-12 * std::max(ma, mb))
        {
            throw std::runtime_error("cuda::md::FixSettle: the two hydrogens of a water must have "
                                     "equal mass — SETTLE's closed form assumes an isosceles "
                                     "triangle. Use FixRattle for an asymmetric rigid triple.");
        }
        rows.push_back({io->second, ia->second, ib->second});
        row_masses.insert(row_masses.end(), {mass[static_cast<std::size_t>(io->second)], ma});
    }
    destroy({ctx.runtime, ctx.frame});
    state_->n_waters = static_cast<int>(rows.size());
    if constexpr (kPositionCorrection)
    {
        const double lo = *std::ranges::min_element(row_masses);
        const double hi = *std::ranges::max_element(row_masses);
        state_->two_float = two_float::is_faster();
        for (const double scale : {lo, hi, d_oh_, d_hh_, d_oh_ / dt_, d_hh_ / dt_})
            state_->two_float &= two_float::fits(scale);
    }
#ifndef ATV_GPU_HIP
    state_->members.resize(n);
    for (const auto& row : rows)
        state_->members[row.x] = state_->members[row.y] = state_->members[row.z] = true;
    int device = 0;
    ATV_CUDA_CHECK(cudaGetDevice(&device));
    ATV_CUDA_CHECK(cudaDeviceGetAttribute(&state_->warp_size, cudaDevAttrWarpSize, device));
#endif
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&state_->rows, rows.size() * sizeof(int3)));
    ATV_CUDA_CHECK(cudaMemcpy(state_->rows, rows.data(), rows.size() * sizeof(int3), cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&state_->ref, 6 * rows.size() * sizeof(mixed_t)));
    ATV_CUDA_CHECK(cudaMemset(state_->ref, 0, 6 * rows.size() * sizeof(mixed_t)));
}

Component::ProjectionRows FixSettle::projection_rows_() const
{
    if (typeid(*this) != typeid(FixSettle) || state_->members.empty())
        return {};
    return {ProjectionRows::Solver::settle, &state_->members};
}

void FixSettle::launch(const LaunchContext& ctx)
{
    const int nw = state_->n_waters;
    if (nw == 0)
        return;
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& f = ctx.frame;
    const auto& a = f.atoms;
    const Positions pos{a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr};
    // Spread the register-heavy water solves across SMs while the
    // independent distance clusters are running.
    const int block = ctx.concurrent_projection ? state_->warp_size : cuda::kDefaultBlock;
    const int grid = cuda::grid_size(nw, block);
    with_integration_type(state_->two_float, [&]<class Real>() {
        auto* const ref = static_cast<Real*>(state_->ref);
        if (ctx.at(ATV::md::Phase::initial_integrate))
        {
            settle_snapshot<Real>
                <<<grid, block, 0, stream>>>(pos, state_->rows, ref, nw, ctx.runtime.host_box, f.force_fault);
        }
        else if (ctx.at(ATV::md::Phase::post_integrate))
        {
            settle_positions<Real><<<grid, block, 0, stream>>>(
                pos, a.vx, a.vy, a.vz, static_cast<mixed_t>(1.0 / dt_), a.mass, state_->rows, ref, nw,
                static_cast<mixed_t>(d_oh_), static_cast<mixed_t>(d_hh_), ctx.runtime.host_box, f.force_fault);
        }
        else if (ctx.at(ATV::md::Phase::final_integrate))
        {
            settle_velocities<Real><<<grid, block, 0, stream>>>(pos, a.vx, a.vy, a.vz, a.mass, state_->rows, nw,
                                                                kVelocityRoundoff * static_cast<mixed_t>(d_oh_ / dt_),
                                                                ctx.runtime.host_box, f.force_fault);
        }
    });
    ATV_CUDA_CHECK(cudaGetLastError());
}

void FixSettle::destroy(const DestroyContext& /*ctx*/)
{
    cudaFree(state_->rows);
    cudaFree(state_->ref);
    *state_ = {};
    ++row_epoch_;
}

std::size_t FixSettle::memory_bytes() const
{
    return static_cast<std::size_t>(state_->n_waters) * (sizeof(int3) + 6 * sizeof(mixed_t));
}

} // namespace ATV::cuda::md
