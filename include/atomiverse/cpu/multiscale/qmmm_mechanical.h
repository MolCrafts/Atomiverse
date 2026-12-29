/// @file cpu/multiscale/qmmm_mechanical.h
/// @brief Mechanical QM/MM: vacuum QM engine + classical QM–MM LJ/Coulomb.
#pragma once

#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/multiscale/internal/qm_mm_vdw.h"
#include "atomiverse/cpu/multiscale/internal/qm_subsystem.h"

namespace ATV::cpu
{

/// @brief Mechanical embedding: E_QM(vacuum) + E_QM–MM^{LJ} + E_QM–MM^{Coul}.
///
/// The QM region comes from `kAtomQm`. Any `QmEvaluator` can evaluate it.
/// Coordinates and classical charges must be finite on every row.
/// In periodic cells the QM region must fit in the nearest images around
/// its first atom. Each link follows the minimum image from its QM host.
/// A zero-length link after imaging is rejected before engine preparation.
/// External charges on a borrowed engine are cleared before evaluation.
/// Classical cross-Coulomb reads both sides' `kAtom_charge` (QM charges may
/// be nonzero — unlike electrostatic embedding).
///
/// QM–MM pairs come from the driver's neighbor list, which must cover the
/// cutoff, and interact through their nearest image.
class QmmmMechanical : public Potential, public NeighborConsumer
{
  public:
    bool requires_full_frame() const override { return true; }
    const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    AccReal neighbor_cutoff() const override { return vdw_.cutoff(); }
    NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    /// @brief Couple real QM and MM sites with a single global cutoff.
    /// @param cross_lj QM–MM LJ table (Lorentz–Berthelot fill).
    /// @param lj_cutoff LJ and classical Coulomb cutoff in run length units.
    QmmmMechanical(const std::vector<LJTypeCoeff>& cross_lj, double lj_cutoff);

    std::string name() const override { return "qmmm_mechanical"; }

    /// @brief Choose where the hydrogen of each cut bond sits.
    /// @param g Fraction from the QM atom to its MM partner, 0 < g < 1.
    /// @throws std::invalid_argument when `g` is out of range.
    void set_link_scale(double g) { sub_.set_link_scale(g); }
    /// @return Fraction from the QM atom to its MM partner.
    [[nodiscard]] double link_scale() const { return sub_.link_scale(); }
    /// @brief Choose whether every ordinary launch starts from a fresh guess.
    /// @param reset True drops the electronic history before each launch.
    void set_reset_history_each_launch(bool reset) { sub_.set_reset_history_each_launch(reset); }
    /// @return Whether each launch drops the electronic history.
    [[nodiscard]] bool reset_history_each_launch() const { return sub_.reset_history_each_launch(); }

    /// @brief Transfer the vacuum method to this coupling.
    /// @param e QM engine to own.
    /// @return This coupling.
    template <typename E>
    void set_evaluator(E&& e)
        requires(!std::is_lvalue_reference_v<E>)
    {
        sub_.set_evaluator(std::forward<E>(e));
    }
    /// @brief Borrow a vacuum method.
    /// @param e QM engine that must outlive this coupling.
    /// @return This coupling.
    template <typename E>
    void set_evaluator_ref(E& e)
    {
        sub_.set_evaluator_ref(e);
    }
    template <typename E>
    void set_evaluator(E&) = delete;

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

} // namespace ATV::cpu
