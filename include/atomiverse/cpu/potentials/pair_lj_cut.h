/// @file cpu/potentials/pair_lj_cut.h
/// @brief PairLJCut — 12-6 with shifted potential (CPU).
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/core/lj_type_table.h"
#include "atomiverse/cpu/component/curvature_protocol.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"
#include "atomiverse/cpu/potentials/pair.h"
#include "atomiverse/cpu/potentials/pair_curvature.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

namespace ATV::internal
{
struct Charmm14;
}

namespace ATV::cpu
{

/// @brief Lennard-Jones 12-6, shifted at the cutoff by default.
///
/// V(r) = 4ε[(σ/r)¹² − (σ/r)⁶] − V_shift   (V_shift = 0 with set_energy_shift(false))
/// F(r) = (24ε/r)·[2·(σ/r)¹² − (σ/r)⁶]·r̂
///
/// Optional special-bonds: 1-2 / 1-3 / 1-4 weights multiply pair energy and
/// force. Scale 0 drops the pair; Amber/GAFF uses
/// `set_special_bonds(0.0, 0.0, 0.5)`. Lists come from `kAtom_nspecial` /
/// `kAtom_special` (via `Frame::build_special_list`). Default: no specials.
///
/// Walked by `md::PairLoop` (chunk-owned force slots, Newton's 3rd law) with
/// the SIMD ket loop as its row kernel (Track B.2, 1.21× over scalar on
/// NEON64).
///
/// Configurational temperature uses the ordinary derivatives inside each
/// cutoff. The energy shift and volume-only tail have zero position
/// derivatives. The force jump at the cutoff contributes no shell term
/// to this estimator.
class PairLJCut : public Pair, public CurvatureSource
{
  public:
    /// @param epsilon Well depth [eV].
    /// @param sigma   Size parameter [Å].
    /// @param cutoff  Cutoff distance [Å].
    PairLJCut(double epsilon, double sigma, double cutoff);

    /// @brief Per-type constructor: one Lennard-Jones system, fully specified.
    ///
    /// Use this whenever the system has more than one element. It takes no system-wide epsilon/sigma.
    ///
    /// The table is completed by the rules of `core/lj_type_table.h`: a pair
    /// without a row mixes from the diagonals (Lorentz–Berthelot by default);
    /// an explicit (i,j) row overrides the mix and
    /// uses its own `cutoff` (unset = `cutoff` below). A type without a
    /// diagonal row in an unlisted pair gets epsilon = 0 and does not interact (e.g. the hydrogens of TIP3P). With the
    /// energy shift on (the default, `set_energy_shift`) every pair is shifted to zero at its own
    /// cutoff.
    /// The neighbor cutoff this style reports is the largest
    /// per-pair cutoff (LJ or r⁻⁴).
    ///
    /// @code
    ///   // TIP3P: the LJ site is on oxygen only.
    ///   sim.set_evaluator(cpu::PairLJCut{{{8, 8, eps_OO, sigma_OO}}, cutoff});
    ///
    ///   // Cu-Ni alloy: give the like-pairs, let Lorentz-Berthelot mix the rest.
    ///   sim.set_evaluator(cpu::PairLJCut{{{29, 29, eps_Cu, sig_Cu},
    ///                               {28, 28, eps_Ni, sig_Ni}}, cutoff});
    /// @endcode
    ///
    /// **Performance.** The single-type constructor keeps the hoisted SIMD ket
    /// loop. The typed SIMD loop broadcasts identical resolved coefficients
    /// or gathers them by neighbor type when they vary. A table with r⁻⁴
    /// rows runs the scalar per-pair kernel.
    ///
    /// @param coeffs Type-pair coefficients; must not be empty.
    /// @param cutoff Global LJ cutoff [Å] for rows that name none.
    /// @param mix Rule for missing LJ pairs.
    /// @throws std::invalid_argument if `coeffs` is empty, a type is negative,
    ///         epsilon < 0, or a sigma/cutoff is <= 0.
    PairLJCut(std::vector<LJTypeCoeff> coeffs, double cutoff, LJCutMix mix = LJCutMix::arithmetic);

    /// @brief Mixing rule for unlisted LJ pairs.
    /// @return Rule selected at construction.
    [[nodiscard]] LJCutMix mix() const { return mix_; }

    /// @brief Change ONE entry of the coefficient table after construction.
    ///
    /// A mutator, not a builder step: the table already exists, this edits a cell of it.
    /// Adding a type pair the constructor did not mention is allowed (the table grows),
    /// which is what makes it useful for a parameter scan. A larger per-pair cutoff
    /// raises the reported neighbor cutoff.
    ///
    /// @param row Type pair, epsilon [eV], sigma [Å] and optional cutoff [Å].
    /// @throws std::logic_error if this PairLJCut is single-type (there is no table).
    void set_type_coeff(const LJTypeCoeff& row);

    /// @brief Add a force-shifted r⁻⁴ attraction on listed type pairs.
    ///
    /// U(r) = −S [ (σ/r)⁴ − (σ/r_c)⁴ + 4 (σ/r_c)⁴ (r/r_c − 1) ] for r < r_c,
    /// else 0, so U and F vanish at r_c (`ATV::r4_attraction`). Evaluated in
    /// the same per-pair table walk as LJ, scaled by the same special-bond
    /// weight, and part of energy and virial. Pairs without a row have no such
    /// term. Replaces any rows set before; the neighbor cutoff grows to cover
    /// the largest r_c.
    ///
    /// @param rows Rows {type_i, type_j, S [eV], σ [Å], r_c [Å]}.
    /// @throws std::logic_error on a single-type PairLJCut (no type table).
    /// @throws std::invalid_argument on a negative type, non-finite S, or
    ///         σ / r_c <= 0.
    void set_r4_attraction(std::vector<R4TypeCoeff> rows);

    /// @brief True when a per-type coefficient table is active (scalar path).
    [[nodiscard]] bool is_multi_type() const { return table_.has_value(); }

    [[nodiscard]] std::string name() const override { return "lj"; }
    /// A pure function of the geometry (no trial-dependent state).
    [[nodiscard]] bool trial_invariant() const override { return true; }

    /// @brief Enable/disable "special bonds" exclusions. See the class-level
    /// special-bonds description for full semantics.
    void set_special_bonds(double s12, double s13, double s14);

    /// @brief Analytic LJ tail energy and pressure beyond each pair's own
    ///        cutoff (homogeneous g(r) = 1, `ATV::lj_tail_pair`; the r⁻⁴ term
    ///        has no tail).
    ///
    /// Global per-type counts (every atom one type on the single-type form)
    /// are gathered on the first evaluation after `build()`; every step adds
    /// E = etail/V to the energy and ptail/V to each diagonal virial
    /// component at the current box volume. Independent of the energy shift.
    /// Default off (same on `cuda::PairLJCut`).
    /// @param on Whether the tail is added.
    void set_tail_correction(bool on);
    /// @brief Whether analytic tails assume fixed type populations.
    [[nodiscard]] bool tail_correction() const noexcept { return tail_; }

    /// @brief Enable/disable per-pair virial (stress) accumulation.
    ///
    /// The pair virial (6 Voigt components) feeds the pressure / barostat
    /// path only; a plain NVE run never consumes it. Disabling it when no
    /// stress consumer is active skips both SIMD and scalar virial products.
    /// Forces and energy are unaffected. Enabled by default.
    void set_compute_stress(bool on);

    /// @brief Energy shift: subtract V(r_c) from every counted pair (per-type
    ///        form: at that pair's own cutoff) so the energy is continuous at
    /// the cutoff. Read at `build()`. Forces are unaffected. On by default.
    void set_energy_shift(bool on);

    /// @brief The per-type table reads the neighbour's force-field type
    /// (`k_type[j]`); the single-pair form reads no type at all.
    static constexpr std::array kTypedGhosts = {
        GhostField::read_stable(kAtom_type, "PairLJCut"),
    };
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        if (table_)
            return kTypedGhosts;
        return {};
    }

    /// @brief Supply curvature for the 12-6 potential.
    /// @return This pair style.
    /// @throws std::runtime_error if an r^-4 attraction is configured.
    CurvatureSource* as_curvature_source() override;

    /// @brief Add the Hessian action, Laplacian and gradient of the total Laplacian.
    /// @param ctx Force configuration with its current neighbor list.
    /// @param rows Vector and accumulators in the units of CurvatureRows.
    void add_curvature(const LaunchContext& ctx, const CurvatureRows& rows) override;

    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

    /// @brief Resident heap bytes: the exclusion map + filtered neighbor
    /// list (special-bonds runs); chunk force buffers belong to the Runtime.
    /// Classified under the "Pair" category by the driver memory summary.
    [[nodiscard]] std::size_t memory_bytes() const override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    friend struct ATV::internal::Charmm14;
    /// @brief Report the largest per-pair cutoff as this style's cutoff.
    void refresh_cutoff_(const LJTypeTable& table);

    double epsilon_, sigma_;

    LJCutMix mix_ = LJCutMix::arithmetic;
    /// Per-type coefficient table (`core/lj_type_table.h`). Empty = the
    /// single-epsilon fast path. Resolved at `build()` over every type the
    /// Frame carries.
    std::optional<LJTypeTable> table_;
    int n_types_ = 0; ///< Types the resolved table covers (0 before build).
    bool constant_lj_ = false;
    std::vector<std::uint8_t> active_lj_types_;
    // Neighbor build whose row types were last checked against the table.
    const PairList* types_source_ = nullptr;
    unsigned long long types_version_ = 0;
    double sigma6_, cutoff_sq_{}, v_shift_;

    /// Energy shift — see set_energy_shift. Applied at build().
    bool energy_shift_ = true;

    // Special-bonds weights. Amber: (0, 0, 0.5).
    double s12_ = 1.0, s13_ = 1.0, s14_ = 1.0;

    bool tail_ = false;
    bool tail_ready_ = false;
    /// E_tail = etail_pref_/V; each diagonal virial += ptail_pref_/V.
    double etail_pref_ = 0.0, ptail_pref_ = 0.0;

    // When false, the inner loop skips the 6-component pair virial and the
    // final stress write (computed only when the virial is due). Forces/energy
    // are unchanged. Default true to preserve behavior for pressure/NPT runs.
    bool compute_stress_ = true;

    internal::SpecialPairRows special_;
    // Uniform rows shorter than a SIMD batch share one scalar walk.
    std::vector<std::array<int, 2>> short_pairs_;
    std::vector<std::pair<std::size_t, int>> offsets_;
    std::vector<int> full_rows_;
    PairList inner_;
    std::array<std::vector<StorageReal>, 3> reference_;
    const PairList* split_source_ = nullptr;
    unsigned long long split_version_ = 0;
    md::CurvatureLoop curvature_;
    md::PairLoop loop_; ///< shared CPU pair walk (cached row partition)
};

} // namespace ATV::cpu
