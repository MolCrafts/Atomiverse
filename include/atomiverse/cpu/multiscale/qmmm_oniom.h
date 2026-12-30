/// @file cpu/multiscale/qmmm_oniom.h
/// @brief Two- or three-layer subtractive ONIOM connection evaluator.
#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/multiscale/internal/classical_nonbonded.h"
#include "atomiverse/cpu/multiscale/internal/qm_subsystem.h"

namespace ATV::cpu
{

/// @brief Two- or three-layer ONIOM (subtractive) energy/forces.
///
/// \f[
///   E = E_{\mathrm{high}}(\mathrm{model})
///     + E_{\mathrm{low}}(\mathrm{real})
///     - E_{\mathrm{low}}(\mathrm{model})
/// \f]
///
/// - **model** — QM atoms from Frame `kAtomQm` (high also gets topology-derived
///   link H via `QmSubsystem`).
/// - **high** — any vacuum `QmEvaluator` (`set_evaluator`).
/// - **low** — classical nonbonded (LJ table + optional Coulomb) on the full
///   Frame and on the model atom set.
///
/// With middle engines, the binary mask atoms.qm_intermediate must contain
/// the model. Each boundary gets its own link hydrogens. L uses real atoms
/// only. The electronic subtotal is H(S) - M(S) + M(I).
///
/// Compose under `MD` / `Minimize` / `Evaluate` like other QM/MM evaluators.
/// Do **not** also bind the same classical low table via a second evaluator
/// (double-counts \(E_{\mathrm{low}}(\mathrm{real})\)).
///
/// The coupling is mechanical ONIOM (no electrostatic embedding of high in the MM
/// environment). Svensson et al., *J. Phys. Chem.* **100**, 19357 (1996).
///
/// The low level walks the driver's neighbor list, which must cover the
/// cutoff. Two real atoms interact through their nearest image, including
/// cut bonds. In a fixed periodic cell each compact molecular layer is
/// reconstructed around its first prepared atom. Each link follows the
/// nearest displacement from its own host. No cell virial or lattice sum.
class QmmmOniom : public Potential, public NeighborConsumer
{
  public:
    bool requires_full_frame() const override { return true; }
    const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    AccReal neighbor_cutoff() const override { return low_.cutoff(); }
    NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Half; }
    /// @param low_lj Low-level LJ diagonals/pairs (Lorentz–Berthelot fill).
    /// @param cutoff Low-level nonbonded cutoff [Å].
    /// @param with_coulomb Include classical Coulomb among low pairs.
    QmmmOniom(const std::vector<LJTypeCoeff>& low_lj, double cutoff, bool with_coulomb = false);

    std::string name() const override { return "qmmm_oniom"; }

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

    template <typename E>
    void set_evaluator(E&& e)
        requires(!std::is_lvalue_reference_v<E>)
    {
        sub_.set_evaluator(std::forward<E>(e));
    }
    template <typename E>
    void set_evaluator_ref(E& e)
    {
        sub_.set_evaluator_ref(e);
    }
    template <typename E>
    void set_evaluator(E&) = delete;

    /// @brief Borrow distinct vacuum engines for M(I) and M(S).
    /// @param intermediate Engine for atoms.qm_intermediate (I).
    /// @param model Same method for atoms.qm (S). Charges may differ.
    /// @return This evaluator, computing H(S) - M(S) + M(I) + L(R) - L(I).
    template <class E>
    void set_middle_evaluators_ref(E& intermediate, E& model)
    {
        if (&intermediate == &model || sub_.engine() == &model || sub_.engine() == &intermediate)
            throw std::invalid_argument("ONIOM requires three distinct engines");
        auto middle = std::make_unique<Middle>();
        middle->intermediate.set_evaluator_ref(intermediate);
        middle->model.set_evaluator_ref(model);
        middle->same_method();
        middle_ = std::move(middle);
    }

    /// @brief Select the required Frame schema.
    /// @return True when atoms.qm_intermediate is required.
    bool has_middle_evaluators() const { return middle_ != nullptr; }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    /// @brief Whether both low terms include truncated Coulomb.
    /// @return True when the parent Frame must supply charges.
    bool with_coulomb() const { return low_.with_coulomb(); }

    double last_high_energy() const { return e_high_; }
    double last_low_real_energy() const { return e_low_real_; }
    /// @brief Classical subtraction in either mode.
    /// @return L(S) for two layers or L(I) for three, in run units.
    double last_low_model_energy() const { return e_low_model_; }
    int last_n_links() const { return sub_.last_n_links(); }

    /// @brief Middle model observation before subtraction.
    /// @return M(S) in run units, zero without middle engines.
    double last_middle_model_energy() const { return middle_ ? middle_->ms : 0; }
    /// @brief Middle intermediate observation.
    /// @return M(I) in run units, zero without middle engines.
    double last_middle_intermediate_energy() const { return middle_ ? middle_->mi : 0; }
    /// @brief Intermediate classical observation before subtraction.
    /// @return L(I) in run units, zero without middle engines.
    double last_low_intermediate_energy() const { return middle_ ? e_low_model_ : 0; }
    /// @brief Intermediate link count.
    /// @return Number of cuts at the intermediate boundary.
    int last_n_intermediate_links() const { return middle_ ? middle_->intermediate.last_n_links() : 0; }

  private:
    struct Middle
    {
        multiscale::internal::QmSubsystem intermediate{kAtomQmIntermediate};
        multiscale::internal::QmSubsystem model{kAtomQm, true};
        // Validate matching Hamiltonians. Only known equivalent solves may cancel.
        bool same_method() const;
        bool cancel = false;
        double ms = 0, mi = 0;
    };
    std::unique_ptr<Middle> middle_;
    multiscale::internal::QmSubsystem sub_;
    multiscale::internal::ClassicalNonbonded low_;
    double e_high_ = 0;
    double e_low_real_ = 0;
    double e_low_model_ = 0;
};

} // namespace ATV::cpu
