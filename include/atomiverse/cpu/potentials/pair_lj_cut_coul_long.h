/// @file cpu/potentials/pair_lj_cut_coul_long.h
/// @brief Fused LJ 12-6 + real-space coul/long — one neighbor walk (CPU).
///
/// Multi-type LJ (`core/lj_type_table.h`: selectable mixing, per-pair LJ
/// cutoffs), LJ and Coulomb special scales, optional r⁻⁴ attraction. erfc(αr)
/// is evaluated analytically (`cpu/potentials/ewald_erfc.h`, ~1 ulp), the same
/// function as `cuda::PairLJCutCoulLong`; there is no tabulated mode.
/// Reciprocal space is a separate `KSpacePME` / `KSpacePPPM`.
#pragma once

#include <array>
#include <span>

#include <cstdint>
#include <string>
#include <vector>

#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/core/lj_type_table.h"
#include "atomiverse/cpu/component/long_range_protocol.h"
#include "atomiverse/cpu/potentials/internal/screened_lj_walk.h"
#include "atomiverse/cpu/potentials/pair.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

namespace ATV::cpu
{

/// @brief Fused `lj/cut/coul/long` with multi-type LJ and Amber specials.
class PairLJCutCoulLong : public Pair, public LongRangeParticipant
{
  public:
    /// @brief The fused kernel reads the neighbour charge (`q_ptr[j]`) and
    /// force-field type (`type_ptr[j]`, the LJ table index).
    /// @return This style's ghost declarations.
    static constexpr std::array kGhosts = {
        GhostField::read_stable(kAtom_charge, "PairLJCutCoulLong"),
        GhostField::read_stable(kAtom_type, "PairLJCutCoulLong"),
    };
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override { return kGhosts; }

    /// @brief Construct from LJ type rows.
    ///
    /// Unlisted pairs mix from the diagonals using the selected rule; a row's own `cutoff` sets that pair's LJ cutoff, unset rows
    /// use `cutoff`. Coulomb always uses `cutoff`. Defaults: Amber specials
    /// (`set_special_bonds_amber`), shifted LJ, no tail correction. The
    /// neighbor cutoff is max(`cutoff`, every LJ / r⁻⁴ cutoff).
    ///
    /// @param coeffs  Diagonal (and optional off-diagonal) LJ type pairs.
    /// @param alpha   Ewald α [1/Å] — must match the KSpace component.
    /// @param cutoff  Coulomb cutoff and global LJ cutoff [Å].
    /// @param mix Rule for missing LJ pairs, independent of Coulomb.
    /// @throws std::invalid_argument on an empty table, a bad row, or a
    ///         non-positive α / cutoff.
    PairLJCutCoulLong(std::vector<LJTypeCoeff> coeffs, double alpha, double cutoff,
                      LJCutMix mix = LJCutMix::arithmetic);

    /// @brief Mixing rule for unlisted LJ pairs.
    /// @return Rule selected at construction.
    [[nodiscard]] LJCutMix mix() const { return mix_; }

    [[nodiscard]] std::string name() const override { return "lj/cut/coul/long"; }
    /// A pure function of the geometry (no trial-dependent state).
    [[nodiscard]] bool trial_invariant() const override { return true; }

    [[nodiscard]] const LongRangeParticipant* as_long_range_participant() const override { return this; }
    [[nodiscard]] LongRangeContract long_range_contract() const override
    {
        return {LongRangeRole::RealSpace, alpha_, static_cast<AccReal>(cut_coul_), static_cast<AccReal>(0)};
    }

    /// @brief Amber `special_bonds amber`: LJ (0,0,0.5), coul (0,0,5/6).
    void set_special_bonds_amber();

    /// @brief Explicit LJ / Coulomb special scales.
    void set_special_bonds(double lj12, double lj13, double lj14, double c12, double c13, double c14);

    /// @brief Change ONE entry of the LJ coefficient table after
    ///        construction (same semantics as `PairLJCut::set_type_coeff`).
    ///
    /// Adds or overrides the (i, j) row (a later row wins); a type pair the
    /// constructor did not name extends the table. Takes effect at the next
    /// `build()`. A larger per-pair LJ cutoff raises the reported neighbor
    /// cutoff; the Coulomb cutoff is unchanged.
    /// @param row Type pair, ε [eV], σ [Å] and optional LJ cutoff [Å].
    /// @throws std::invalid_argument on a negative type, ε < 0, or a
    ///         σ / cutoff <= 0.
    void set_type_coeff(const LJTypeCoeff& row);

    /// @brief Add a force-shifted r⁻⁴ attraction on listed type pairs.
    ///
    /// U(r) = −S [ (σ/r)⁴ − (σ/r_c)⁴ + 4 (σ/r_c)⁴ (r/r_c − 1) ] for r < r_c,
    /// else 0 (`ATV::r4_attraction`); evaluated in the same table walk as
    /// LJ, scaled by the LJ special weight, part of energy and virial. An
    /// ATV-native term. Replaces earlier rows; the neighbor cutoff grows to
    /// cover the largest r_c.
    /// @param rows Rows {type_i, type_j, S [eV], σ [Å], r_c [Å]}.
    /// @throws std::invalid_argument on a negative type, non-finite S, or
    ///         σ / r_c <= 0.
    void set_r4_attraction(std::vector<R4TypeCoeff> rows);

    void set_compute_stress(bool on);

    /// @brief Energy shift: subtract each pair's V_LJ at its own LJ cutoff so
    ///        the LJ energy is zero there. Default on (same on
    ///        `cuda::PairLJCutCoulLong`). Turn it off when the tail correction
    ///        is on.
    void set_energy_shift(bool on);

    /// @brief Analytic LJ tail energy and pressure beyond each pair's own LJ
    ///        cutoff (homogeneous g(r) = 1, `ATV::lj_tail_pair`; the r⁻⁴ term
    ///        has no tail). Global per-type counts are gathered on the first
    ///        evaluation after `build()`; every step adds E = etail/V to the
    ///        energy and ptail/V to each diagonal virial component at the
    ///        current box volume. Default off (same on
    ///        `cuda::PairLJCutCoulLong`).
    /// @param on Whether the tail is added.
    void set_tail_correction(bool on);

    /// @brief Force switch: from `inner` to each pair's LJ cutoff the r⁻¹² and
    ///        r⁻⁶ forces gain a quadratic and cubic term so force and its
    ///        derivative vanish at the cutoff; the energy is the matching
    ///        integral, zero at the cutoff (`set_energy_shift` is then moot).
    ///        Bonded pairs (any special tier) keep the unswitched LJ.
    ///        Incompatible with `set_tail_correction`.
    /// @param inner Switch radius r₁ [Å]; 0 (default) disables the switch.
    ///        `build()` throws unless r₁ is below every active LJ cutoff.
    /// @throws std::invalid_argument for a negative or non-finite radius.
    void set_force_switch(double inner);

    /// @brief Potential switch: between `inner` and each pair's LJ cutoff the
    ///        LJ energy is multiplied by 1 − 10x³ + 15x⁴ − 6x⁵, x = (r − r₁)/
    ///        (r_c − r₁), and the force is its derivative; below r₁ both are
    ///        plain LJ (`set_energy_shift` is then moot). Bonded pairs (any
    ///        special tier) keep the unswitched LJ. Incompatible with
    ///        `set_force_switch` and `set_tail_correction`.
    /// @param inner Switch radius r₁ [Å]; 0 (default) disables the switch.
    ///        `build()` throws unless r₁ is below every active LJ cutoff.
    /// @throws std::invalid_argument for a negative or non-finite radius.
    void set_potential_switch(double inner);

    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;
    [[nodiscard]] std::size_t memory_bytes() const override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    /// @brief Report max(Coulomb, LJ, r⁻⁴ cutoffs) as this style's cutoff.
    void refresh_cutoff_();
    double alpha_ = 0.0;
    double cut_coul_ = 0.0;   ///< Coulomb cutoff [Å].
    double cut_coulsq_ = 0.0; ///< [Å²]
    double cut_sq_ = 0.0;     ///< Largest pair cutoff squared [Å²].

    LJCutMix mix_ = LJCutMix::arithmetic;
    /// Per-pair table (lj1..lj4, cut_ljsq, offset, r⁻⁴), resolved at build()
    /// over every type the Frame carries.
    LJTypeTable table_;
    double lj12_ = 1.0, lj13_ = 1.0, lj14_ = 1.0;
    double c12_ = 1.0, c13_ = 1.0, c14_ = 1.0;

    double switch_inner_ = 0;     ///< Force-switch radius [Å]; 0 = off.
    double potential_switch_ = 0; ///< Potential-switch radius [Å]; 0 = off.
    /// Per type pair, laid out like the LJ table; empty when off.
    std::vector<internal::LJForceSwitch> switch_pairs_;
    bool energy_shift_ = true;
    bool tail_ = false;

    bool compute_stress_ = true;
    internal::ScreenedLJWalk walk_;
};

} // namespace ATV::cpu
