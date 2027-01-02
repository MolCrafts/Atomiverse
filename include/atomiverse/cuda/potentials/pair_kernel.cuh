/// @file cuda/potentials/pair_kernel.cuh
/// @brief Pair terms of the CUDA cluster-tile engine: the per-pair math of
///        `core/pair_kernel.h` plus the per-slot parameters a tile carries.
///
/// A term is what one pair style hands the engine
/// (`src/cuda/potentials/internal/cluster_tile.cuh`):
/// - `Param`: the static per-atom parameters of one cluster slot (charge,
///   type, Lorentz–Berthelot halves), gathered into slot order at every
///   neighbor rebuild and exchanged between lanes by `shfl`;
/// - `param(row)`: the parameters of one frame row;
/// - `pair(r2, a, b)`: the `core/pair_kernel.h` contribution — `fpair` with
///   force on i `= -fpair·(r_j - r_i)` and the pair energy — of one pair the
///   engine already holds inside its outer cutoff (`0 < r2 < cut2`); a term
///   masks only its own narrower cutoffs.
///
/// Untyped LJ and real-space Coulomb are `potentials::LJKernel` and
/// `potentials::CoulKernel` themselves; the typed table and the per-atom
/// Lorentz–Berthelot form add only their parameter lookup. `Sum` composes two
/// terms into one tile walk.
///
/// nvcc only (warp shuffles).
#pragma once

#include <cstddef>

#include "atomiverse/core/dpd.h"
#include "atomiverse/core/lj_type_table.h"
#include "atomiverse/core/pair_kernel.h"
#include "atomiverse/cuda/device/warp.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"

namespace ATV::cuda::tile
{

using Contribution = potentials::PairContribution<force_t>;

/// Stable metadata follows the neighbor rebuild. Velocity follows the
/// integrator and must be read even when the packed list survives a step.
struct Dpd
{
    struct Param
    {
        long long tag;
        int type;
    };
    struct Site
    {
        Param id;
        mixed_t x, y, z;
    };
    struct Result
    {
        force_t fpair, energy, fvirial;
    };

    const std::int64_t* tags;
    const int* types;
    const double* amplitudes;
    std::size_t width;
    double cutoff, gamma, sigma, inv_sqrt_dt;
    std::uint64_t seed, origin;
    const mixed_t *vx, *vy, *vz;
    const long long* device_step;
    long long step;

    __device__ Param param(int i) const { return {tags[i], types ? types[i] : 0}; }
    __device__ Site live(Param id, int i) const { return i >= 0 ? Site{id, vx[i], vy[i], vz[i]} : Site{}; }
    __device__ static Site shfl(Site p, int lane)
    {
        return {{warp::shuffle_converged(p.id.tag, lane), warp::shuffle_converged(p.id.type, lane)},
                warp::shuffle_converged(p.x, lane),
                warp::shuffle_converged(p.y, lane),
                warp::shuffle_converged(p.z, lane)};
    }
    __device__ Result pair(force_t r2, Site i, Site j, force_t dx, force_t dy, force_t dz) const
    {
        const potentials::internal::DpdPair law{r2, cutoff, amplitudes[i.id.type * width + j.id.type]};
        if (law.weight == 0)
            return {};
        double force = law.conservative;
        if (gamma != 0)
        {
            const double dot = dx * (j.x - i.x) + dy * (j.y - i.y) + dz * (j.z - i.z);
            const double theta =
                potentials::internal::dpd_gaussian(seed, origin + current_step(device_step, step), i.id.tag, j.id.tag);
            force = law.force(dot, gamma, sigma, inv_sqrt_dt, theta);
        }
        return {static_cast<force_t>(force), static_cast<force_t>(law.energy), static_cast<force_t>(law.conservative)};
    }
};

/// @brief Radial derivatives of one pair energy U(r) for the curvature
///        (configurational-temperature) walk: `d1` = U′ [eV/Å], `d2` = U″
///        [eV/Å²], `lap` = U″ + 2U′/r [eV/Å²] and `dlap` = d(lap)/dr
///        [eV/Å³]. The CUDA twin of `cpu::RadialCurvature`.
struct RadialCurvature
{
    force_t d1, d2, lap, dlap;
};

/// One resolved (type_i, type_j) record of `LJTypeTable` in force_t (lj1..lj4,
/// squared cutoff, offset, and the r^-4 constants).
struct TypedPairCoeff
{
    force_t lj1, lj2, lj3, lj4, cut_ljsq, offset;
    force_t r4_a, r4_cutsq, r4_rc5inv, r4_e0;
};

// A zero well depth can still carry a positive cutoff. Disable the LJ
// inverse powers in both tiles and listed pairs, leaving r^-4 independent.
inline TypedPairCoeff typed_coeff(const LJPairCoeff& c)
{
    const auto cut2 = c.epsilon == 0 ? force_t{0} : static_cast<force_t>(c.cut_ljsq);
    return {static_cast<force_t>(c.lj1),
            static_cast<force_t>(c.lj2),
            static_cast<force_t>(c.lj3),
            static_cast<force_t>(c.lj4),
            cut2,
            static_cast<force_t>(c.offset),
            static_cast<force_t>(c.r4_a),
            static_cast<force_t>(c.r4_cutsq),
            static_cast<force_t>(c.r4_rc5inv),
            static_cast<force_t>(c.r4_e0)};
}

/// @brief The repulsive power of a typed LJ form over the r⁻⁶ factor: 12-6 is
///        r⁻⁶ again; `potentials::class2::Repulsion` gives the class2 9-6
///        (r⁻³).
struct Repulsion126
{
    __device__ force_t operator()(force_t r6inv) const { return r6inv; }
};

/// @brief Typed LJ + r⁻⁴ of one record, scaled by `scale`: forcelj = r6inv (lj1
///        rep − lj2) and evdwl = r6inv (lj3 rep − lj4) − offset inside
///        cut_ljsq, the r⁻⁴ term inside its own cutoff. Shared with the
///        special-bond passes.
template <class Repulsion = Repulsion126>
__device__ __forceinline__ Contribution typed_lj(const TypedPairCoeff* c, force_t r2, force_t scale)
{
    Contribution out{0, 0};
    // rsqrt, not a division: shared with the Coulomb term of a Sum.
    const force_t inv = rsqrt(r2);
    const force_t inv2 = inv * inv;
    if (r2 < __ldg(&c->cut_ljsq))
    {
        const force_t r6inv = inv2 * inv2 * inv2;
        const force_t rep = Repulsion{}(r6inv);
        out.fpair = scale * inv2 * r6inv * (__ldg(&c->lj1) * rep - __ldg(&c->lj2));
        out.energy = scale * (r6inv * (__ldg(&c->lj3) * rep - __ldg(&c->lj4)) - __ldg(&c->offset));
    }
    if (r2 < __ldg(&c->r4_cutsq))
    {
        const R4Term<force_t> t = r4_attraction<force_t>(r2, __ldg(&c->r4_a), __ldg(&c->r4_rc5inv), __ldg(&c->r4_e0));
        out.fpair += scale * t.fpair;
        out.energy += scale * t.energy;
    }
    return out;
}

/// @brief Single-type shifted LJ (`potentials::LJKernel`); the engine's
///        outer cutoff is the LJ cutoff, so the unmasked form is exact.
struct LJ
{
    potentials::LJKernel kernel;
    struct Param
    {
    };
    __device__ Param param(int /*unused*/) const { return {}; }
    __device__ static Param shfl(Param p, int /*unused*/) { return p; }
    __device__ Contribution pair(force_t r2, Param /*unused*/, Param /*unused*/) const
    {
        return kernel.raw(r2, static_cast<force_t>(0), static_cast<force_t>(0));
    }
};

/// @brief Single-type shifted Yukawa, Buckingham or Morse law.
template <class Law>
struct Radial
{
    Law kernel;
    using Param = LJ::Param;
    __device__ Param param(int /*unused*/) const { return {}; }
    __device__ static Param shfl(Param p, int /*unused*/) { return p; }
    __device__ Contribution pair(force_t r2, Param /*unused*/, Param /*unused*/) const { return kernel.raw(r2); }
};

/// @brief Per-type LJ table (+ r⁻⁴), each pair inside its own cut_ljsq;
///        `Repulsion` selects the LJ form (`typed_lj`).
template <class Repulsion>
struct TypedLJForm
{
    const TypedPairCoeff* table = nullptr;
    int n_types = 0;
    const int* type = nullptr; ///< Frame type column (rebuild gather).
    struct Param
    {
        int type;
    };
    __device__ Param param(int row) const { return {type[row]}; }
    __device__ static Param shfl(Param p, int lane) { return {warp::shuffle_converged(p.type, lane)}; }
    __device__ Contribution pair(force_t r2, Param a, Param b) const
    {
        return typed_lj<Repulsion>(table + static_cast<std::size_t>(a.type) * n_types + b.type, r2,
                                   static_cast<force_t>(1));
    }
};
using TypedLJ = TypedLJForm<Repulsion126>;

/// @brief Lorentz–Berthelot LJ from per-atom halves at one cutoff: σ_ij =
///        σ_i/2 + σ_j/2, 4ε_ij = (2√ε_i)(2√ε_j), optionally shifted at the
///        cutoff.
struct LorentzBerthelotLJ
{
    const force_t* sigma_half = nullptr;   ///< Per frame row (rebuild gather).
    const force_t* epsilon_root = nullptr; ///< Per frame row: 2√ε.
    force_t inv_rc2 = 0;                   ///< 1/r_c² of the shift.
    bool shift = false;
    struct Param
    {
        force_t sigma_half, epsilon_root;
    };
    __device__ Param param(int row) const { return {sigma_half[row], epsilon_root[row]}; }
    __device__ static Param shfl(Param p, int lane)
    {
        return {warp::shuffle_converged(p.sigma_half, lane), warp::shuffle_converged(p.epsilon_root, lane)};
    }
    __device__ Contribution pair(force_t r2, Param a, Param b) const
    {
        // Negative roots denote inert sites, even at a separation where sr6 overflows.
        if (a.epsilon_root < 0 || b.epsilon_root < 0)
            return {};
        const force_t sig = a.sigma_half + b.sigma_half;
        const force_t eps = a.epsilon_root * b.epsilon_root;
        const force_t inv = rsqrt(r2);
        const force_t inv2 = inv * inv;
        const force_t sr2 = sig * sig * inv2;
        const force_t sr6 = sr2 * sr2 * sr2;
        Contribution out{eps * (12 * sr6 - 6) * sr6 * inv2, eps * sr6 * (sr6 - 1)};
        if (shift)
        { // offset at the common cutoff
            const force_t sc2 = sig * sig * inv_rc2;
            const force_t sc6 = sc2 * sc2 * sc2;
            out.energy -= eps * sc6 * (sc6 - 1);
        }
        return out;
    }
};

/// @brief Real-space Ewald Coulomb (`potentials::CoulKernel`), masked at
///        its own cutoff when that is inside the engine's outer cutoff.
struct Coulomb
{
    potentials::CoulKernel kernel;
    const force_t* charge = nullptr; ///< Frame charge column.
    bool masked = false;             ///< Coulomb cutoff < outer cutoff.
    struct Param
    {
        force_t q;
    };
    __device__ Param param(int row) const { return {charge[row]}; }
    __device__ static Param shfl(Param p, int lane) { return {warp::shuffle_converged(p.q, lane)}; }
    __device__ Contribution pair(force_t r2, Param a, Param b) const
    {
        if (masked && !(r2 < static_cast<force_t>(kernel.cutoff_sq)))
            return {0, 0};
        return kernel.raw(r2, a.q, b.q);
    }
    /// @brief Derivatives of q_i q_j k_e erfc(αr)/r (`cpu::CoulLong::
    ///        add_curvature`): with c = 2α/√π and e = exp(−α²r²),
    ///        ∇²U = 2α²c·e and its radial derivative −4α⁴c·r·e.
    __device__ RadialCurvature curvature(force_t r2, Param a, Param b, force_t excluded = 0) const
    {
        if (masked && !(r2 < static_cast<force_t>(kernel.cutoff_sq)))
            return {0, 0, 0, 0};
        const auto alpha = static_cast<force_t>(kernel.alpha);
        const force_t c = static_cast<force_t>(potentials::CoulKernel::kEwaldF) * alpha;
        const force_t qq = static_cast<force_t>(kernel.qqr2e) * a.q * b.q;
        const force_t r = sqrt(r2);
        const force_t inv_r = static_cast<force_t>(1) / r;
        const force_t e = exp(-alpha * alpha * r2);
        const force_t erfc_r = erfc(alpha * r) - excluded;
        const force_t ce = c * e;
        const force_t g1 = -erfc_r * inv_r * inv_r - ce * inv_r;
        const force_t g2 = static_cast<force_t>(2) * erfc_r * inv_r * inv_r * inv_r +
                           static_cast<force_t>(2) * ce * inv_r * inv_r + static_cast<force_t>(2) * alpha * alpha * ce;
        const force_t a2 = alpha * alpha;
        return {qq * g1, qq * g2, qq * static_cast<force_t>(2) * a2 * ce,
                -qq * static_cast<force_t>(4) * a2 * a2 * ce * r};
    }
};

/// One resolved (type_i, type_j) record of `cuda::PairBorn` in force_t;
/// `set == 0` marks a type pair without a row (it does not interact).
struct BornPairCoeff
{
    force_t A, inv_rho, sigma, C, D, offset;
    int set;
};

/// @brief Born–Mayer–Huggins pair per type pair (`cpu::PairBorn`): U = A
///        e^{(σ−r)/ρ} − C/r⁶ + D/r⁸ − offset inside the engine's outer cutoff.
struct TypedBorn
{
    const BornPairCoeff* table = nullptr;
    int n_types = 0;
    const int* type = nullptr; ///< Frame type column (rebuild gather).
    struct Param
    {
        int type;
    };
    __device__ Param param(int row) const { return {type[row]}; }
    __device__ static Param shfl(Param p, int lane) { return {warp::shuffle_converged(p.type, lane)}; }
    __device__ const BornPairCoeff* coeff(Param a, Param b) const
    {
        return table + static_cast<std::size_t>(a.type) * n_types + b.type;
    }
    __device__ Contribution pair(force_t r2, Param a, Param b) const
    {
        const BornPairCoeff* c = coeff(a, b);
        if (!__ldg(&c->set))
            return {0, 0};
        // −U′/r = (A/ρ) e^{(σ−r)/ρ} / r − 6C/r⁸ + 8D/r¹⁰.
        const force_t r = sqrt(r2);
        const force_t inv_r2 = static_cast<force_t>(1) / r2;
        const force_t inv_r6 = inv_r2 * inv_r2 * inv_r2;
        const force_t inv_r8 = inv_r6 * inv_r2;
        const force_t inv_rho = __ldg(&c->inv_rho);
        const force_t ae = __ldg(&c->A) * exp((__ldg(&c->sigma) - r) * inv_rho);
        const force_t C = __ldg(&c->C);
        const force_t D = __ldg(&c->D);
        return {ae * inv_rho * (r * inv_r2) - static_cast<force_t>(6) * C * inv_r8 +
                    static_cast<force_t>(8) * D * inv_r8 * inv_r2,
                ae - C * inv_r6 + D * inv_r8 - __ldg(&c->offset)};
    }
    /// @brief U′ = −(A/ρ)e + 6C/r⁷ − 8D/r⁹, U″ = (A/ρ²)e − 42C/r⁸ + 72D/r¹⁰,
    ///        U‴ = −(A/ρ³)e + 336C/r⁹ − 720D/r¹¹ (`cpu::PairBorn::
    ///        add_curvature`).
    __device__ RadialCurvature curvature(force_t r2, Param a, Param b) const
    {
        const BornPairCoeff* c = coeff(a, b);
        if (!__ldg(&c->set))
            return {0, 0, 0, 0};
        const force_t r = sqrt(r2);
        const force_t inv_r = static_cast<force_t>(1) / r;
        const force_t inv_r2 = inv_r * inv_r;
        const force_t inv_r6 = inv_r2 * inv_r2 * inv_r2;
        const force_t inv_r8 = inv_r6 * inv_r2;
        const force_t k = __ldg(&c->inv_rho);
        const force_t ae = __ldg(&c->A) * exp((__ldg(&c->sigma) - r) * k);
        const force_t C = __ldg(&c->C);
        const force_t D = __ldg(&c->D);
        const force_t d1 =
            -ae * k + static_cast<force_t>(6) * C * inv_r6 * inv_r - static_cast<force_t>(8) * D * inv_r8 * inv_r;
        const force_t d2 =
            ae * k * k - static_cast<force_t>(42) * C * inv_r8 + static_cast<force_t>(72) * D * inv_r8 * inv_r2;
        const force_t d3 = -ae * k * k * k + static_cast<force_t>(336) * C * inv_r8 * inv_r -
                           static_cast<force_t>(720) * D * inv_r8 * inv_r2 * inv_r;
        return {d1, d2, d2 + static_cast<force_t>(2) * d1 * inv_r,
                d3 + static_cast<force_t>(2) * d2 * inv_r - static_cast<force_t>(2) * d1 * inv_r2};
    }
};

/// @brief Beutler LJ with a hard-cutoff energy shift.
struct LJSoft
{
    potentials::internal::BeutlerKernel law{1, 0, 1};
    force_t sigma6 = 0, eps4 = 0, shift = 0;
    using Param = LJ::Param;
    __device__ Param param(int /*unused*/) const { return {}; }
    __device__ static Param shfl(Param p, int /*unused*/) { return p; }
    __device__ bool singular_at_zero(Param /*unused*/, Param /*unused*/) const { return law.offset == 0; }
    __device__ potentials::internal::SoftContribution<force_t> pair(force_t r2, Param /*unused*/,
                                                                    Param /*unused*/) const
    {
        return law.lj(r2, sigma6, eps4, shift);
    }
};

/// @brief Beutler Coulomb in the run's units, including dielectric.
struct CoulSoft
{
    potentials::internal::BeutlerKernel law{1, 0, 1};
    const force_t* charge = nullptr;
    force_t k = 0, inv_rc = 0;
    using Param = Coulomb::Param;
    __device__ Param param(int row) const { return {charge[row]}; }
    __device__ static Param shfl(Param p, int lane) { return Coulomb::shfl(p, lane); }
    __device__ bool singular_at_zero(Param a, Param b) const { return law.offset == 0 && a.q != 0 && b.q != 0; }
    __device__ potentials::internal::SoftContribution<force_t> pair(force_t r2, Param a, Param b) const
    {
        if (a.q == 0 || b.q == 0)
            return {};
        return law.coulomb(r2, k * a.q * b.q, inv_rc);
    }
};

/// @brief Two terms in one tile walk.
template <class A, class B>
struct Sum
{
    A a;
    B b;
    struct Param
    {
        A::Param a;
        B::Param b;
    };
    __device__ Param param(int row) const { return {a.param(row), b.param(row)}; }
    __device__ static Param shfl(Param p, int lane) { return {A::shfl(p.a, lane), B::shfl(p.b, lane)}; }
    __device__ Contribution pair(force_t r2, Param i, Param j) const
    {
        const Contribution ca = a.pair(r2, i.a, j.a);
        const Contribution cb = b.pair(r2, i.b, j.b);
        return {ca.fpair + cb.fpair, ca.energy + cb.energy};
    }
};

} // namespace ATV::cuda::tile
