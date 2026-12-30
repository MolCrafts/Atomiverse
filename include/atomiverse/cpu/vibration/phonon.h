/// @file cpu/vibration/phonon.h
/// @brief cpu::vib::Phonon — finite-displacement supercell phonon driver.
///
/// Crystal counterpart of `cpu::vib::Hessian`. Builds an optional supercell,
/// assembles Cartesian force constants by central differences, mass-weights,
/// and diagonalizes the full \(3N\) dynamical matrix at Γ.
///
/// @code{.cpp}
///   cpu::vib::Phonon phonon(/*na=*/1, /*nb=*/1, /*nc=*/1);
///   phonon.set_neighbor(cpu::NeighborList<>{rc, 0.3, 1, 0, true});
///   phonon.on(ATV::vib::Phase::force).add(cpu::StillingerWeber{pot});
///   phonon.build();
///   cpu::vib::PhononResult r = phonon.run(unit_cell);
/// @endcode
#pragma once

#include <memory>
#include <stdexcept>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/bias.h"
#include "atomiverse/cpu/component/gpw.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/component/path_coupling.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/vibration/displace_step.h"
#include "atomiverse/cpu/vibration/hessian_accumulator.h"
#include "atomiverse/cpu/vibration/hessian_workspace.h"
#include "atomiverse/cpu/vibration/internal/acoustic_sum_rule.h"
#include "atomiverse/cpu/vibration/mass_weighting.h"
#include "atomiverse/cpu/vibration/phonon_diagonalizer.h"
#include "atomiverse/cpu/vibration/phonon_result.h"
#include "atomiverse/cpu/vibration/reference_geometry.h"
#include "atomiverse/cpu/vibration/supercell.h"
#include "atomiverse/cpu/vibration/symmetrize.h"

namespace ATV::cpu::vib
{

/// @brief Supercell Γ-point phonons from displacements or supplied Cartesian force constants.
///
/// Finite differences take a fixed \(6N_\mathrm{sc}\) displacement budget + one finalize
/// pass (same budget shape as `Hessian`).
class Phonon : public Driver<ATV::vib::Phase>
{
  public:
    /// @brief Finite displacements require the complete supercell on each rank.
    bool requires_full_frame() const override { return true; }

    /// @brief Construct with 1×1×1 (phonons of the given cell at Γ).
    Phonon() : Phonon(1, 1, 1) {}

    /// @brief Construct with explicit supercell factors.
    /// @param na Repeats along lattice vector a (≥ 1).
    /// @param nb Repeats along lattice vector b (≥ 1).
    /// @param nc Repeats along lattice vector c (≥ 1).
    /// @param acoustic_sum_rule Project out Cartesian translations before mass weighting.
    /// @throws std::invalid_argument when a factor is below 1.
    Phonon(int na, int nb, int nc, bool acoustic_sum_rule = false)
        : na_(na), nb_(nb), nc_(nc), acoustic_sum_rule_(acoustic_sum_rule)
    {
        this->set_units("metal");
        if (na < 1 || nb < 1 || nc < 1)
            throw std::invalid_argument("Phonon: supercell factors na,nb,nc must be ≥ 1");
        // Structural FD chain (no molecular TR diagonalizer / thermochem).
        this->bind_defaults(ReferenceGeometry{workspace_.get()});
        this->bind_defaults(DisplaceStep{workspace_.get()});
        this->bind_defaults(HessianAccumulator{workspace_.get()});
        if (acoustic_sum_rule_)
        {
            this->on(ATV::vib::Phase::diagonalize)
                .add(Symmetrize{workspace_.get()}, -2)
                .add(internal::AcousticSumRule{workspace_.get()}, -1);
        }
        else
        {
            this->bind_defaults(Symmetrize{workspace_.get()});
        }
        this->bind_defaults(MassWeighting{workspace_.get()});
        this->bind_defaults(PhononDiagonalizer{workspace_.get()});
        // Clean force accumulator each displacement (classical pair styles).
        this->on(ATV::vib::Phase::force).add(cpu::ZeroForces{}, -1000);
        this->on(ATV::vib::Phase::force).add(cpu::ZeroEnergy{}, -999);
    }

    /// @return Supercell repeats along lattice vector a.
    [[nodiscard]] int na() const { return na_; }
    /// @return Supercell repeats along lattice vector b.
    [[nodiscard]] int nb() const { return nb_; }
    /// @return Supercell repeats along lattice vector c.
    [[nodiscard]] int nc() const { return nc_; }

    /// @brief Whether the returned force constants obey the translational sum rule by projection.
    /// @return True when projection is enabled on both input paths.
    [[nodiscard]] bool acoustic_sum_rule() const { return acoustic_sum_rule_; }

    /// @brief Run FD phonons on `unit` (expanded by `na×nb×nc` internally).
    ///
    /// The input stays unchanged, including on failure. The final pass restores
    /// the work geometry and computes the spectrum without evaluating forces.
    /// Read displaced forces during the 6N displacement steps only.
    ///
    /// @param unit Unit-cell system (positions [Å]).
    /// @return Γ-point spectrum of the supercell.
    PhononResult run(cpu::Frame& unit);

    /// @brief Diagonalize supplied supercell force constants without a force plan.
    /// @param unit Unit cell with positions [Å] and atomic numbers accepted by mass_amu().
    /// @param hessian_ev_ang2 Finite symmetric 3N × 3N matrix [eV/Å²], ordered
    ///        by ia, ib, ic, unit atom, then xyz (fastest).
    /// @return Supercell Γ modes and the Cartesian matrix used for dispersion.
    PhononResult run_from_cartesian(const cpu::Frame& unit, xt::xtensor<double, 2> hessian_ev_ang2);

    /// @brief Most recent successful result from either input path.
    const PhononResult& last_result() const { return last_result_; }

  protected:
    void install_defaults() override
    {
        const auto s = this->scan_pending_infra_();
        this->throw_if_missing_neighbor_list_(s, "Phonon",
                                              "Add `phonon.set_neighbor(cpu::NeighborList<>{cutoff, "
                                              "skin})`.");
        // The workspace (R0, Hessian rows/columns, normal modes) is indexed
        // by the row order the caller handed in, and DisplaceStep restores R0
        // by row. An atom sort at the setup rebuild or a later one would
        // scramble that map silently. Drop sorting for the provider's life, as
        // Minimize and MC do for their row-indexed state.
        this->for_each_pending_mut([](cpu::Component& c) {
            if (cpu::NeighborProvider* np = c.neighbor_provider())
                np->forbid_row_reordering();
        });
    }

    void validate_components() const override
    {
        this->require_force();
        this->require_hessian();
    }

  private:
    PhononResult publish(HessianWorkspace& ws, int n_unit);
    int na_;
    int nb_;
    int nc_;
    bool acoustic_sum_rule_;
    std::unique_ptr<HessianWorkspace> workspace_{std::make_unique<HessianWorkspace>()};
    PhononResult last_result_;
};

} // namespace ATV::cpu::vib
