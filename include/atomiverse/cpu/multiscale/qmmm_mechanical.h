/// @file cpu/multiscale/qmmm_mechanical.h
/// @brief Mechanical QM/MM: vacuum QM engine + classical QM–MM LJ/Coulomb.
#pragma once

#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/multiscale/internal/qm_mm_vdw.h"
#include "atomiverse/cpu/multiscale/internal/qm_subsystem.h"

namespace ATV {
namespace cpu {

/// @brief Mechanical embedding: E_QM(vacuum) + E_QM–MM^{LJ} + E_QM–MM^{Coul}.
///
/// The QM region comes from `kAtomQm`. Any `QmEngine` can evaluate it.
/// Requested stress includes the capped vacuum and cross-pair virials.
/// Coordinates and classical charges must be finite on every row.
/// In periodic cells the QM region must fit in the nearest images around
/// its first atom. Each link follows the minimum image from its QM host.
/// A zero-length link after imaging is rejected before engine preparation.
/// External charges on a borrowed engine are cleared before evaluation.
/// Classical cross-Coulomb reads both sides' `kAtom_charge` (QM charges may
/// be nonzero — unlike electrostatic embedding).
class QmmmMechanical : public Potential {
  public:
    bool requires_full_frame() const override { return true; }
    /// @brief Couple real QM and MM sites with a single global cutoff.
    /// @param cross_lj QM–MM LJ table (Lorentz–Berthelot fill).
    /// @param lj_cutoff LJ and classical Coulomb cutoff in run length units.
    QmmmMechanical(std::vector<LJTypeCoeff> cross_lj, double lj_cutoff);

    std::string name() const override { return "qmmm_mechanical"; }

    /// @brief Link-H scale g ∈ (0,1). Region cuts come from Frame bonds×mask.
    /// @return Mutable dimensionless scale, initially 0.709.
    double& link_scale() { return sub_.link_scale; }
    /// @brief Control guess reuse on ordinary launches.
    /// @return Mutable history reset flag.
    bool& reset_history_each_launch() {
        return sub_.reset_history_each_launch();
    }

    /// @brief Transfer the vacuum method to this coupling.
    /// @param e QM engine to own.
    /// @return This coupling.
    template <typename E,
              std::enable_if_t<!std::is_lvalue_reference_v<E>, int> = 0>
    QmmmMechanical& set_engine(E&& e) {
        sub_.set_engine(std::forward<E>(e));
        return *this;
    }
    /// @brief Borrow a vacuum method.
    /// @param e QM engine that must outlive this coupling.
    /// @return This coupling.
    template <typename E>
    QmmmMechanical& set_engine_ref(E& e) {
        sub_.set_engine_ref(e);
        return *this;
    }
    template <typename E>
    QmmmMechanical& set_engine(E&) = delete;

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    /// @brief Read the last evaluation.
    /// @return Capped vacuum energy in run units.
    double last_qm_energy() const { return e_qm_; }
    /// @brief Read the last evaluation.
    /// @return Cross LJ plus cross Coulomb in run units, excluding MM–MM.
    double last_mm_energy() const { return e_vdw_ + e_coul_; }
    /// @brief Read the last evaluation.
    /// @return Cross Coulomb energy in run units.
    double last_coul_energy() const { return e_coul_; }
    /// @brief Read the last evaluation.
    /// @return Number of link hydrogens.
    int last_n_links() const { return sub_.last_n_links(); }

  private:
    multiscale::internal::QmSubsystem sub_;
    multiscale::internal::QmMmVdw vdw_;
    double e_qm_ = 0, e_vdw_ = 0, e_coul_ = 0;
};

} // namespace cpu
} // namespace ATV
