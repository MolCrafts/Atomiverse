/// @file cuda/potentials/pair_lj_cut_coul_long.cu
/// @brief LJ and Ewald real-space Coulomb on the cluster-tile engine, plus the
///        sparse Ewald special-bond exception correction.
/// A few atom parameters are fused per slot, a warp exchanges its J data by
/// rotation, and special-bond exceptions run in a separate pass. Each typed
/// pair reads its record (`core/lj_type_table.h`) from a read-only device
/// table. The exception pass applies the pair cutoffs: LJ only for r² <
/// cut_ljsq(i, j), Coulomb including the −(1 − factor_coul) qq/r correction
/// only for r² < cut_coulsq. The LJ tail correction adds etail/V to the energy
/// and ptail/V to the diagonal of the virial.

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/lj_force_switch.h"
#include "atomiverse/core/internal/lj_potential_switch.h"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/core/lj_type_table.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/energy_term.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_kernel.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut_coul_long.cuh"
#include "internal/cluster_tile.cuh"
#include "internal/lj_tail.cuh"
#include "internal/screened_pair.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <map>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace ATV::cuda
{
namespace
{
// Preserve the unshifted table for the sparse listed-pair pass.
struct SwitchRow
{
    force_t a, b, offset;

    explicit SwitchRow(const ATV::internal::LJForceSwitch& sw)
        : a(static_cast<force_t>(sw.quadratic_force)), b(static_cast<force_t>(sw.cubic_force)),
          offset(static_cast<force_t>(sw.energy_offset))
    {
    }
};

struct SwitchedLJ : tile::TypedLJ
{
    const SwitchRow* rows;
    force_t inner;

    __device__ tile::Contribution pair(force_t r2, Param i, Param j) const
    {
        const auto k = static_cast<std::size_t>(i.type) * n_types + j.type;
        auto out = tile::typed_lj(table + k, r2, static_cast<force_t>(1));
        if (r2 < __ldg(&table[k].cut_ljsq))
        {
            const auto sw = rows[k];
            out.energy += sw.offset;
            if (r2 > inner * inner)
            {
                const force_t inv = rsqrt(r2);
                const force_t x = r2 * inv - inner;
                out.fpair += x * x * (sw.a + x * sw.b) * inv;
                out.energy -= x * x * x * (sw.a / 3 + x * sw.b / 4);
            }
        }
        return out;
    }
};

struct PotentialSwitchedLJ : tile::TypedLJ
{
    const force_t* inverse_width;
    force_t inner;

    __device__ tile::Contribution pair(force_t r2, Param i, Param j) const
    {
        const auto k = static_cast<std::size_t>(i.type) * n_types + j.type;
        auto out = tile::typed_lj(table + k, r2, static_cast<force_t>(1));
        if (r2 > inner * inner && r2 < __ldg(&table[k].cut_ljsq))
        {
            const force_t inv = rsqrt(r2);
            ATV::internal::switch_lj_potential(r2 * inv, inv, inner, __ldg(inverse_width + k), out.energy, out.fpair);
        }
        return out;
    }
};

// At a common cutoff without r^-4 only the four unshifted coefficients
// vary. Keep their table rounding (including cross overrides) and exchange
// just one index per lane. A negative index denotes an entirely inert row.
struct alignas(16) SwitchCoeff
{
    force_t lj1, lj2, lj3, lj4;
};

struct UniformSwitchLJ
{
    const SwitchCoeff* coeff;
    const int* type;
    const int* index;
    int stride;
    force_t inner, inverse_width;

    using Param = tile::TypedLJ::Param;
    __device__ Param param(int row) const { return {index[type[row]]}; }
    __device__ static Param shfl(Param p, int lane) { return tile::TypedLJ::shfl(p, lane); }
    __device__ tile::Contribution pair(force_t r2, Param i, Param j) const
    {
        if ((i.type | j.type) < 0)
            return {};
        return pair(r2, rsqrt(r2), coeff[static_cast<std::size_t>(i.type) * stride + j.type]);
    }
    __device__ __forceinline__ tile::Contribution pair(force_t r2, force_t inv, const SwitchCoeff& c) const
    {
        const force_t inv2 = inv * inv;
        const force_t inv6 = inv2 * inv2 * inv2;
        tile::Contribution out{inv2 * inv6 * (c.lj1 * inv6 - c.lj2), inv6 * (c.lj3 * inv6 - c.lj4)};
        if (r2 > inner * inner)
            ATV::internal::switch_lj_potential(r2 * inv, inv, inner, inverse_width, out.energy, out.fpair);
        return out;
    }
};

// −U′/r of a screened pair of unit charges in units of the Coulomb constant,
// by the general formula.
struct ScreeningFormula
{
    potentials::CoulKernel kernel;
    explicit ScreeningFormula(potentials::CoulKernel general) : kernel(general) { kernel.qqr2e = 1; }
    ScreeningFormula() = default;
    __device__ __forceinline__ force_t operator()(force_t r2, force_t /*inverse_r*/) const
    {
        return kernel.raw(r2, force_t{1}, force_t{1}).fpair;
    }
};

// The same as 1/r³ − P(r²). Ewald screening multiplies the bare Coulomb
// force by E(r) = erfc(αr) + (2/√π) αr exp(−α²r²) (Essmann et al., J. Chem.
// Phys. 103, 8577 (1995), eq. 2.5), so P is what the screening takes away:
// P(r²) = (1 − E(r))/r³, the field of a Gaussian charge. It is an entire
// function of r², so a polynomial in t = 2r²/r_c² − 1 replaces the
// exponential, the reciprocal and the erfc fit, and needs no r.
template <int Degree>
struct ScreeningPolynomial
{
    force_t scale = 0;
    force_t c[Degree + 1] = {};

    ScreeningPolynomial() = default;
    ScreeningPolynomial(double alpha, double cutoff) : scale(static_cast<force_t>(2 / (cutoff * cutoff)))
    {
        // Interpolate at the Chebyshev nodes, then collect powers of t
        // from T_{j+1} = 2t T_j − T_{j−1}.
        constexpr int n = Degree + 1;
        double power[n] = {};
        double previous[n] = {};
        double current[n] = {1};
        for (int j = 0; j < n; ++j)
        {
            double weight = 0;
            for (int k = 0; k < n; ++k)
            {
                const double node = std::numbers::pi * (k + 0.5) / n;
                const double r = cutoff * std::sqrt(0.5 * (1 + std::cos(node)));
                weight += (j ? 2.0 : 1.0) / n * screened_away(alpha, r) * std::cos(j * node);
            }
            double next[n] = {};
            for (int i = 0; i < n; ++i)
            {
                power[i] += weight * current[i];
                next[i] = (i ? (j ? 2 : 1) * current[i - 1] : 0) - previous[i];
            }
            std::copy(current, current + n, previous);
            std::copy(next, next + n, current);
        }
        for (int i = 0; i < n; ++i)
            c[i] = static_cast<force_t>(power[i]);
    }

    __device__ __forceinline__ force_t operator()(force_t r2, force_t inverse_r) const
    {
        const force_t t = fma(r2, scale, force_t{-1});
        force_t value = c[Degree];
#pragma unroll
        for (int k = Degree - 1; k >= 0; --k)
            value = fma(value, t, c[k]);
        return inverse_r * (inverse_r * inverse_r) - value;
    }

  private:
    static double screened_away(double alpha, double r)
    {
        const double z = alpha * r;
        const double f = potentials::CoulKernel::kEwaldF;
        // Near zero the closed form subtracts nearly equal numbers:
        // (1 − E)/z³ = f Σ_k (−z²)^k / (k! (k + 3/2)).
        if (z < 0.1)
        {
            double sum = 0;
            double term = 1;
            for (int k = 0; k < 8; ++k)
            {
                sum += term / (k + 1.5);
                term *= -z * z / (k + 1);
            }
            return f * alpha * alpha * alpha * sum;
        }
        return (std::erf(z) - f * z * std::exp(-z * z)) / (r * r * r);
    }
};

// 1/√x for the pair loop: the instruction of the device without the scaling
// of subnormal x around it. They become zero and the result infinite, like
// every inverse power of so small a distance in the force.
__device__ __forceinline__ float inverse_root(float x)
{
#ifdef ATV_GPU_HIP
    return rsqrt(x);
#else
    float root;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(root) : "f"(x));
    return root;
#endif
}
__device__ __forceinline__ double inverse_root(double x) { return rsqrt(x); }

// Both errors of −U′/r at one distance, in units of the bare Coulomb force.
struct ScreeningError
{
    double polynomial, formula;
};

template <class Polynomial>
__global__ void compare_screening(Polynomial polynomial, ScreeningFormula formula, double cutoff, int samples,
                                  ScreeningError* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= samples)
        return;
    const double distance = cutoff * (i + 1) / samples;
    const auto r2 = static_cast<force_t>(distance * distance);
    const force_t inv = inverse_root(r2);
    const auto r = sqrt(static_cast<double>(r2));
    const double z = formula.kernel.alpha * r;
    const double exact = erfc(z) + potentials::CoulKernel::kEwaldF * z * exp(-z * z);
    const double bare = r * r * r;
    out[i] = {static_cast<double>(polynomial(r2, inv)) * bare - exact,
              static_cast<double>(formula(r2, inv)) * bare - exact};
}

// Whether the polynomial is at least as accurate as the general formula in
// the arithmetic of this build and device: its largest and its rms error
// over (0, r_c] must not exceed those of the formula.
template <class Polynomial>
bool polynomial_is_accurate(const Polynomial& polynomial, const ScreeningFormula& formula, double cutoff)
{
    constexpr int samples = 1 << 16;
    ScreeningError* device = nullptr;
    ATV_CUDA_CHECK(device_malloc(&device, samples * sizeof(ScreeningError)));
    const ATV::detail::ScopeExit release([device] { cudaFree(device); });
    compare_screening<<<grid_size(samples), kDefaultBlock>>>(polynomial, formula, cutoff, samples, device);
    ATV_CUDA_CHECK(cudaGetLastError());
    std::vector<ScreeningError> errors(samples);
    ATV_CUDA_CHECK(cudaMemcpy(errors.data(), device, samples * sizeof(ScreeningError), cudaMemcpyDeviceToHost));
    ScreeningError largest{};
    ScreeningError squares{};
    for (const auto& e : errors)
    {
        if (!std::isfinite(e.polynomial))
            return false;
        largest = {std::max(largest.polynomial, std::abs(e.polynomial)),
                   std::max(largest.formula, std::abs(e.formula))};
        squares = {squares.polynomial + e.polynomial * e.polynomial, squares.formula + e.formula * e.formula};
    }
    return largest.polynomial <= largest.formula && squares.polynomial <= squares.formula;
}

template <class Screening>
struct UniformSwitchTerm : tile::Sum<UniformSwitchLJ, tile::Coulomb>
{
    Screening screening;
    force_t coulomb; // The Coulomb constant in the precision of the loop.

    // What the loop over the J atoms needs of an I atom.
    struct Home
    {
        const SwitchCoeff* row;
        force_t charge; // Times the Coulomb constant.
        int type;
    };
    __device__ Home home(Param i) const
    {
        const auto row = static_cast<std::size_t>(i.a.type < 0 ? 0 : i.a.type);
        return {a.coeff + row * a.stride, coulomb * i.b.q, i.a.type};
    }

    // The outer guard enforces the common cutoff. Keep the screened
    // calculation converged, but never look up LJ for an inactive pair.
    // Its result may be NaN at zero distance; the last select drops it.
    __device__ __forceinline__ force_t masked_force(force_t r2, const Home& i, Param j, bool active) const
    {
        const force_t inv = inverse_root(r2);
        const force_t coul = i.charge * j.b.q * screening(r2, inv);
        force_t lj = 0;
        if (active && (i.type | j.a.type) >= 0)
            lj = a.pair(r2, inv, i.row[static_cast<unsigned>(j.a.type)]).fpair;
        return active ? lj + coul : force_t{0};
    }
};
template <class Term>
inline constexpr bool uniform_switch = false;
template <class Screening>
inline constexpr bool uniform_switch<UniformSwitchTerm<Screening>> = true;

using PotentialSwitchedTerm = tile::Sum<PotentialSwitchedLJ, tile::Coulomb>;
using SwitchedTerm = tile::Sum<SwitchedLJ, tile::Coulomb>;
using TypedTerm = tile::Sum<tile::TypedLJ, tile::Coulomb>;
using FusedTerm = tile::Sum<tile::LorentzBerthelotLJ, tile::Coulomb>;
} // namespace

struct PairLJCutCoulLong::State
{
    force_t tile_cut2 = 0;
    // Per-atom (σ/2, 2√ε) of the Lorentz–Berthelot tile; table otherwise.
    force_t* sigma = nullptr;
    force_t* epsilon = nullptr;
    SwitchCoeff* coeff = nullptr;
    int* index = nullptr;
    SwitchRow* switches = nullptr;
    force_t* inverse_widths = nullptr;
    template <class Term>
    using Tiles = internal::ScreenedTiles<Term, tile::Repulsion126, uniform_switch<Term>>;
    std::variant<Tiles<FusedTerm>, Tiles<TypedTerm>, Tiles<SwitchedTerm>, Tiles<PotentialSwitchedTerm>,
                 Tiles<UniformSwitchTerm<ScreeningFormula>>, Tiles<UniformSwitchTerm<ScreeningPolynomial<13>>>,
                 Tiles<UniformSwitchTerm<ScreeningPolynomial<15>>>, Tiles<UniformSwitchTerm<ScreeningPolynomial<17>>>>
        tiles;
    State() = default;
    ~State()
    {
        cudaFree(sigma);
        cudaFree(epsilon);
        cudaFree(coeff);
        cudaFree(index);
        cudaFree(switches);
        cudaFree(inverse_widths);
    }
    State(const State&) = delete;
    State& operator=(const State&) = delete;
};
PairLJCutCoulLong::PairLJCutCoulLong(std::vector<LJTypeCoeff> coeffs, double alpha, double cutoff)
    : Pair(cutoff),
      // Refuses an empty table, a bad row and a non-positive cutoff.
      table_(std::move(coeffs), cutoff), alpha_(alpha), cut_coul_(cutoff)
{
    if (!std::isfinite(alpha) || alpha <= 0)
        throw std::invalid_argument("cuda::PairLJCutCoulLong: positive finite alpha required");
    refresh_cutoff_();
    // Same default as cpu::PairLJCutCoulLong.
    set_special_bonds_amber();
}
PairLJCutCoulLong::~PairLJCutCoulLong() = default;
PairLJCutCoulLong::PairLJCutCoulLong(PairLJCutCoulLong&&) noexcept = default;
PairLJCutCoulLong& PairLJCutCoulLong::operator=(PairLJCutCoulLong&&) noexcept = default;

void PairLJCutCoulLong::refresh_cutoff_()
{
    // The pair cutoff is max(cut_lj[i][j], cut_coul); the neighbor list and the
    // tile cutoff test cover the largest of those.
    set_pair_cutoff(std::max(cut_coul_, table_.max_cutoff()));
}
void PairLJCutCoulLong::set_special_bonds_amber()
{
    // AMBER 1-4 scales.
    set_special_bonds(0.0, 0.0, 0.5, 0.0, 0.0, 5.0 / 6.0);
}
void PairLJCutCoulLong::set_special_bonds(double lj12, double lj13, double lj14, double c12, double c13, double c14)
{
    for (double w : {lj12, lj13, lj14, c12, c13, c14})
    {
        if (!std::isfinite(w))
            throw std::invalid_argument("cuda::PairLJCutCoulLong: special-bond weights must be finite");
    }
    lj_[1] = lj12;
    lj_[2] = lj13;
    lj_[3] = lj14;
    coul_[1] = c12;
    coul_[2] = c13;
    coul_[3] = c14;
}
void PairLJCutCoulLong::set_energy_shift(bool on) { shift_ = on; }
void PairLJCutCoulLong::set_type_coeff(const LJTypeCoeff& row)
{
    table_.set_coeff(row);
    refresh_cutoff_();
}
void PairLJCutCoulLong::set_tail_correction(bool on) { tail_ = on; }
void PairLJCutCoulLong::set_r4_attraction(std::vector<R4TypeCoeff> rows)
{
    table_.set_r4(std::move(rows));
    refresh_cutoff_();
}

void PairLJCutCoulLong::set_force_switch(double inner)
{
    switch_inner_ = ATV::internal::LJForceSwitch::checked_inner(inner);
}

void PairLJCutCoulLong::set_potential_switch(double inner)
{
    potential_switch_ = ATV::internal::checked_lj_potential_switch(inner);
}

void PairLJCutCoulLong::build(const BuildContext& ctx)
{
    static const std::string who = "cuda::PairLJCutCoulLong";
    const auto& f = ctx.frame;
    const std::vector<int> types = internal::host_types(f, who);
    state_ = std::make_unique<State>();
    auto& s = *state_;
    const int n = f.n_atoms();
    // Table over every type the Frame carries; a type no row names has no LJ
    // site.
    if (switch_inner_ > 0 && potential_switch_ > 0)
        throw std::invalid_argument(who + ": choose the force switch or the potential switch, not both");
    const bool switched = switch_inner_ > 0 || potential_switch_ > 0;
    if (switched && tail_)
    {
        throw std::invalid_argument("cuda::PairLJCutCoulLong: LJ tail "
                                    "correction requires a hard cutoff");
    }
    table_.build(internal::type_span(types), shift_ && !switched);
    const int nt = table_.n_types();
    // Tail over this build's global type counts.
    tail_pref_ = tail_ ? table_.tail(internal::type_counts(types, nt)) : LJTail{};
    // The per-atom (sigma/2, 2 sqrt(eps)) tile form reproduces the table
    // only for pure Lorentz-Berthelot diagonals at one cutoff (which is the
    // Coulomb cutoff, so the shift offset is per-atom computable too).
    typed_ = switched || !table_.lorentz_berthelot_uniform();
    // A borrowed evaluator can advertise a new cutoff between runs. The
    // tile guard and Coulomb mask must stay with the table until rebuild.
    // In particular, the compact switch and Lorentz-Berthelot tiles rely
    // on this guard alone to stop at the common cutoff.
    const double tile_cut = typed_ ? pair_cutoff() : cut_coul_;
    s.tile_cut2 = static_cast<force_t>(tile_cut * tile_cut);
    // Ordinary tile force excludes every exception. The sparse pass restores
    // the scaled LJ / r^-4 and the real-space Ewald exclusion correction
    // into the partial slots after the tiles.
    const potentials::CoulKernel coul{ctx.runtime.units.coulomb_constant(), alpha_, cut_coul_ * cut_coul_};
    const tile::Coulomb coulomb{coul, f.atoms.charge,
                                /*masked=*/cut_coul_ < tile_cut};
    if (potential_switch_ > 0)
    {
        // Test the resolved table on every build. The tile guard must
        // enforce both cutoffs, even after replacement of a longer row.
        if (!table_.has_r4() && tile_cut == cut_coul_)
        {
            // In a complete square of active types every active type
            // interacts with itself. Verify every entry against that square:
            // a zero coefficient cannot mask an overflowing inverse power.
            std::vector<int> index(nt, -1);
            std::vector<int> active;
            for (int i = 0; i < nt; ++i)
            {
                if (table_(i, i).epsilon != 0)
                {
                    index[i] = static_cast<int>(active.size());
                    active.push_back(i);
                }
            }
            bool uniform = true;
            for (int i = 0; i < nt && uniform; ++i)
            {
                for (int j = 0; j < nt; ++j)
                {
                    const auto& c = table_(i, j);
                    const bool expected = index[i] >= 0 && index[j] >= 0;
                    if ((c.epsilon != 0) != expected || (expected && c.cut_lj != cut_coul_))
                    {
                        uniform = false;
                        break;
                    }
                }
            }
            if (uniform)
            {
                // Every active entry has the same cutoff, hence one width.
                const auto inverse_width = active.empty()
                                               ? force_t{0}
                                               : static_cast<force_t>(ATV::internal::lj_switch_inverse_width(
                                                     table_(active.front(), active.front()), potential_switch_));
                std::vector<SwitchCoeff> coeff;
                coeff.reserve(active.size() * active.size());
                for (int i : active)
                    for (int j : active)
                    {
                        const auto& c = table_(i, j);
                        coeff.push_back({static_cast<force_t>(c.lj1), static_cast<force_t>(c.lj2),
                                         static_cast<force_t>(c.lj3), static_cast<force_t>(c.lj4)});
                    }
                internal::upload_rows(s.index, index);
                internal::upload_rows(s.coeff, coeff);
                const UniformSwitchLJ lj{s.coeff,
                                         f.atoms.type,
                                         s.index,
                                         static_cast<int>(active.size()),
                                         static_cast<force_t>(potential_switch_),
                                         inverse_width};
                const auto build_tiles = [&]<class Screening>(const Screening& screening) {
                    const UniformSwitchTerm<Screening> term{{lj, coulomb}, screening, static_cast<force_t>(coul.qqr2e)};
                    s.tiles.emplace<State::Tiles<UniformSwitchTerm<Screening>>>().build(
                        ctx, table_, types, lj_, coul_, who, [&](const tile::TypedPairCoeff*) { return term; },
                        /*list_all=*/true);
                };
                // The needed degree grows with alpha times the cutoff. Take
                // the shortest polynomial that is accurate enough.
                const ScreeningFormula formula(coul);
                const auto build_polynomial = [&]<int Degree>() {
                    const ScreeningPolynomial<Degree> polynomial(alpha_, cut_coul_);
                    const bool accurate = polynomial_is_accurate(polynomial, formula, cut_coul_);
                    if (accurate)
                        build_tiles(polynomial);
                    return accurate;
                };
                if (!build_polynomial.template operator()<13>() && !build_polynomial.template operator()<15>() &&
                    !build_polynomial.template operator()<17>())
                    build_tiles(formula);
                return;
            }
        }
        std::vector<force_t> widths;
        for (const auto& pair : table_.pairs())
            widths.push_back(static_cast<force_t>(ATV::internal::lj_switch_inverse_width(pair, potential_switch_)));
        internal::upload_rows(s.inverse_widths, widths);
        s.tiles.emplace<State::Tiles<PotentialSwitchedTerm>>().build(
            ctx, table_, types, lj_, coul_, who,
            [&](const tile::TypedPairCoeff* table) {
                return PotentialSwitchedTerm{
                    {{table, nt, f.atoms.type}, s.inverse_widths, static_cast<force_t>(potential_switch_)}, coulomb};
            },
            /*list_all=*/true);
        return;
    }
    if (switched)
    {
        std::vector<SwitchRow> rows;
        ATV::internal::LJForceSwitch::build(table_, switch_inner_, rows);
        internal::upload_rows(s.switches, rows);
        s.tiles.emplace<State::Tiles<SwitchedTerm>>().build(
            ctx, table_, types, lj_, coul_, who,
            [&](const tile::TypedPairCoeff* table) {
                return SwitchedTerm{{{table, nt, f.atoms.type}, s.switches, static_cast<force_t>(switch_inner_)},
                                    coulomb};
            },
            /*list_all=*/true);
        return;
    }
    if (typed_)
    {
        s.tiles.emplace<State::Tiles<TypedTerm>>().build(
            ctx, table_, types, lj_, coul_, who,
            [&](const tile::TypedPairCoeff* table) { return TypedTerm{{table, nt, f.atoms.type}, coulomb}; });
        return;
    }
    std::vector<force_t> sig(n);
    std::vector<force_t> eps(n);
    for (int i = 0; i < n; ++i)
    {
        const LJPairCoeff& d = table_(types[i], types[i]);
        sig[i] = static_cast<force_t>(d.sigma * 0.5);
        // Mark a true zero before rounding the root into force precision.
        eps[i] = d.epsilon == 0 ? force_t{-1} : static_cast<force_t>(2 * std::sqrt(d.epsilon));
    }
    internal::upload_rows(s.sigma, sig);
    internal::upload_rows(s.epsilon, eps);
    std::get<State::Tiles<FusedTerm>>(s.tiles).build(
        ctx, table_, types, lj_, coul_, who, [&](const tile::TypedPairCoeff*) {
            return FusedTerm{{s.sigma, s.epsilon, static_cast<force_t>(1.0 / (cut_coul_ * cut_coul_)), shift_},
                             coulomb};
        });
}

void PairLJCutCoulLong::invalidate_inputs(InputChange changes, const BuildContext& ctx)
{
    // Charges sit in the tiles' slot parameters, gathered at each rebuild.
    if (!state_ || !has_input_change(changes, InputChange::Charge))
        return;
    auto* const stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    std::visit([&](auto& tiles) { tiles.gather(stream); }, state_->tiles);
}

void PairLJCutCoulLong::compute(const LaunchContext& ctx)
{
    if (!internal::screened_pair_ready(ctx, "cuda::PairLJCutCoulLong"))
        return;
    auto& s = *state_;
    auto& f = ctx.frame;
    const auto coul_cut2 = static_cast<force_t>(cut_coul_ * cut_coul_);
    std::visit([&](auto& tiles) { tiles.compute(ctx, s.tile_cut2, alpha_, coul_cut2); }, s.tiles);
    if (tail_)
    {
        internal::launch_lj_tail(
            ctx.runtime.host_box, tail_pref_, energy_term(f.scalars, EnergyKind::Pair, ctx.energy_requested),
            ctx.stress_requested ? f.scalars->stress : nullptr, static_cast<cudaStream_t>(ctx.runtime.stream));
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}

int PairLJCutCoulLong::packed_tiles() const
{
    if (!state_)
        return 0;
    return std::visit([](const auto& tiles) { return tiles.packed_tiles(); }, state_->tiles);
}

int PairLJCutCoulLong::listed_pairs() const
{
    if (!state_)
        return 0;
    return std::visit([](const auto& tiles) { return tiles.listed_pairs(); }, state_->tiles);
}

bool PairLJCutCoulLong::typed_kernel() const { return typed_; }

void PairLJCutCoulLong::destroy(const DestroyContext& ctx)
{
    // Detach the rebuild hook while the neighbor list is certainly alive.
    if (state_)
        std::visit([&](auto& tiles) { tiles.retract(ctx); }, state_->tiles);
    state_.reset();
}
} // namespace ATV::cuda
