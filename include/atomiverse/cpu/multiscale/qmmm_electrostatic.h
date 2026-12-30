/// @file cpu/multiscale/qmmm_electrostatic.h
/// @brief Electrostatic QM/MM coupling: engine slot + mask region + QM–MM LJ.
#pragma once

#include <algorithm>
#include <array>
#include <memory>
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

/// @brief Additive electrostatic QM/MM coupling (Senn–Thiel embedding).
///
/// Owns only QM-involving cross terms:
/// - E_QM[ρ; MM sites] via any embedding-capable `QmEvaluator`
/// - E_QM–MM^vdW via per-type 12-6 LJ
///
/// MM–MM LJ/Coulomb/bonded belong to the user's ordinary MM styles. QM region
/// comes from the `kAtomQm` mask column (see `qm_mask.h`), not a ctor list.
///
/// The embedding sites and the LJ pairs come from the driver's neighbor list,
/// which must cover both cutoffs. The compact QM molecule is reconstructed
/// around its first real atom. Link hydrogens follow minimum-image bonds.
/// Each eligible MM site within the inclusive cutoff is placed once beside
/// its closest reconstructed real QM atom. There is no periodic lattice sum.
class QmmmElectrostatic : public Potential, public NeighborConsumer
{
  public:
    /// @brief An accepted force probe can stand only if the engine also allows it.
    /// @return False if an ordinary launch would reset the electronic history.
    [[nodiscard]] bool trial_invariant() const override;
    bool requires_full_frame() const override { return true; }
    const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    AccReal neighbor_cutoff() const override { return std::max(vdw_.cutoff(), sub_.embed_cutoff()); }
    NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    /// @brief Couple an embedded QM region to selected MM sites.
    /// @param cross_lj QM–MM LJ diagonals/off-diagonals (Lorentz–Berthelot fill).
    /// @param lj_cutoff LJ cutoff [run length].
    /// @param embed_cutoff Embedding site collection cutoff [run length].
    QmmmElectrostatic(const std::vector<LJTypeCoeff>& cross_lj, double lj_cutoff, double embed_cutoff);

    std::string name() const override { return "qmmm_electrostatic"; }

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

    /// @brief Own an embedding-capable engine (heap-stable).
    template <typename E>
    void set_evaluator(E&& e)
        requires(!std::is_lvalue_reference_v<E>)
    {
        sub_.set_evaluator(std::forward<E>(e));
    }

    /// @brief Borrow an embedding-capable engine.
    template <typename E>
    void set_evaluator_ref(E& e)
    {
        sub_.set_evaluator_ref(e);
    }

    template <typename E>
    void set_evaluator(E&) = delete;

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    /// @brief Read the embedded engine contribution.
    /// @return Energy in run units.
    double last_qm_energy() const { return e_qm_; }
    /// @brief Read the cross LJ contribution.
    /// @return Energy in run units.
    double last_vdw_energy() const { return e_vdw_; }
    /// @brief Count the QM/MM cuts.
    /// @return Number of link hydrogens.
    int last_n_links() const { return sub_.last_n_links(); }
    /// @brief Read the force sum after embedding scatter, before LJ.
    /// @return Cartesian components in run force units.
    std::array<double, 3> last_force_residual() const { return sub_.last_force_residual(); }

  private:
    multiscale::internal::QmSubsystem sub_;
    multiscale::internal::QmMmVdw vdw_;
    double e_qm_ = 0;
    double e_vdw_ = 0;
};

} // namespace ATV::cpu
