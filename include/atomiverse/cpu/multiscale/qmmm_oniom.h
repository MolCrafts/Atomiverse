/// @file cpu/multiscale/qmmm_oniom.h
/// @brief Two- or three-layer subtractive ONIOM connection evaluator.
#pragma once

#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/multiscale/internal/classical_nonbonded.h"
#include "atomiverse/cpu/multiscale/internal/qm_subsystem.h"

namespace ATV {
namespace cpu {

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
/// - **high** — any vacuum `QmEngine` (`set_engine`).
/// - **low** — classical nonbonded (LJ table + optional Coulomb) on the full
///   Frame and on the model atom set.
///
/// Compose under `MD` / `Minimize` / `Evaluate` like other QM/MM evaluators.
/// Do **not** also bind the same classical low table via a second evaluator
/// (double-counts \(E_{\mathrm{low}}(\mathrm{real})\)).
///
/// v1 is mechanical ONIOM (no electrostatic embedding of high in the MM
/// environment). Svensson et al., *J. Phys. Chem.* **100**, 19357 (1996).
class QmmmOniom : public Potential {
  public:
    bool requires_full_frame() const override { return true; }
    /// @param low_lj Low-level LJ diagonals/pairs (Lorentz–Berthelot fill).
    /// @param cutoff Low-level nonbonded cutoff [Å].
    /// @param with_coulomb Include classical Coulomb among low pairs.
    QmmmOniom(std::vector<LJTypeCoeff> low_lj, double cutoff,
              bool with_coulomb = false);

    std::string name() const override { return "qmmm_oniom"; }

    /// @brief Link-H scale for both region boundaries [dimensionless].
    double& link_scale() { return sub_.link_scale; }
    bool& reset_history_each_launch() {
        return sub_.reset_history_each_launch();
    }

    template <typename E,
              std::enable_if_t<!std::is_lvalue_reference_v<E>, int> = 0>
    QmmmOniom& set_engine(E&& e) {
        sub_.set_engine(std::forward<E>(e));
        return *this;
    }
    template <typename E>
    QmmmOniom& set_engine_ref(E& e) {
        sub_.set_engine_ref(e);
        return *this;
    }
    template <typename E>
    QmmmOniom& set_engine(E&) = delete;

    /// @brief Borrow distinct vacuum engines for M(I) and M(S).
    /// @param intermediate Engine for atoms.qm_intermediate (I).
    /// @param model Same method for atoms.qm (S). Charges may differ.
    /// @return This evaluator, computing H(S) - M(S) + M(I) + L(R) - L(I).
    template <class E>
    QmmmOniom& set_middle_engines_ref(E& intermediate, E& model) {
        if (&intermediate == &model || sub_.engine() == &model
            || sub_.engine() == &intermediate)
            throw std::invalid_argument(
                "ONIOM requires three distinct engines");
        auto middle = std::make_unique<Middle>();
        middle->intermediate.set_engine_ref(intermediate);
        middle->model.set_engine_ref(model);
        middle->validate = [&intermediate, &model] {
            if constexpr (requires {
                              model.basis;
                              model.ghost_atoms;
                              model.external_field;
                          }) {
                if (intermediate.basis != model.basis
                    || intermediate.ecp != model.ecp
                    || intermediate.x2c != model.x2c
                    || !model.ghost_atoms.empty()
                    || !intermediate.ghost_atoms.empty()
                    || intermediate.external_field != model.external_field)
                    throw std::invalid_argument(
                        "ONIOM requires matching middle Hamiltonians without "
                        "ghosts");
            }
        };
        middle->validate();
        middle_ = std::move(middle);
        return *this;
    }

    /// @brief Select the required Frame schema.
    /// @return True when atoms.qm_intermediate is required.
    bool has_middle_engines() const { return bool(middle_); }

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
    double last_middle_model_energy() const {
        return middle_ ? middle_->ms : 0;
    }
    /// @brief Middle intermediate observation.
    /// @return M(I) in run units, zero without middle engines.
    double last_middle_intermediate_energy() const {
        return middle_ ? middle_->mi : 0;
    }
    /// @brief Intermediate classical observation before subtraction.
    /// @return L(I) in run units, zero without middle engines.
    double last_low_intermediate_energy() const {
        return middle_ ? e_low_model_ : 0;
    }
    /// @brief Intermediate link count.
    /// @return Number of cuts at the intermediate boundary.
    int last_n_intermediate_links() const {
        return middle_ ? middle_->intermediate.last_n_links() : 0;
    }

  private:
    struct Middle {
        multiscale::internal::QmSubsystem intermediate{kAtomQmIntermediate};
        multiscale::internal::QmSubsystem model{kAtomQm, true};
        std::function<void()> validate;
        double ms = 0, mi = 0;
    };
    std::unique_ptr<Middle> middle_;
    multiscale::internal::QmSubsystem sub_;
    multiscale::internal::ClassicalNonbonded low_;
    double e_high_ = 0;
    double e_low_real_ = 0;
    double e_low_model_ = 0;
};

} // namespace cpu
} // namespace ATV
