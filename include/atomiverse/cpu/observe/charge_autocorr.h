/// @file cpu/observe/charge_autocorr.h
/// @brief Electrode total-charge autocorrelation \(C_{QQ}(t)\).
#pragma once

#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/observer.h"

namespace ATV
{
namespace cpu
{

namespace md
{
class ConstPotBO;
}

/// @brief Streaming \(C_{QQ}(\tau)=\langle \delta Q(t)\delta Q(t+\tau)\rangle\).
///
/// Borrows a non-owning `ConstPotBO*` (caller keeps it alive). Samples
/// the charge on group zero every `every` end_of_step launches.
/// Both products and mean use only the last max_lag + 1 samples.
class ChargeChargeAutocorr : public cpu::Observer
{
  public:
    /// @brief Allocate a finite charge history.
    /// @param conp Non-owning pointer to const-pot solver (must outlive this).
    /// @param every Sample stride in MD steps (≥1).
    /// @param max_lag Maximum lag in samples (≥1).
    ChargeChargeAutocorr(md::ConstPotBO* conp, int every = 1, int max_lag = 50);

    std::string name() const override { return "charge_charge_autocorr"; }

    std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::end_of_step, +30)};
    }

    /// @brief Identify the borrowed charge source for driver registration.
    /// @return Solver that must be registered on the same driver.
    const md::ConstPotBO* solver() const { return conp_; }

    void launch(const LaunchContext& ctx) override;

    /// @brief Population variance of retained charges.
    /// @return Variance in e², zero before sampling.
    double C0() const { return C_lag(0); }
    /// @brief Centered covariance averaged over overlapping pairs.
    /// @param lag Delay in retained samples.
    /// @return Covariance in e² or zero for unavailable lags.
    double C_lag(int lag) const;
    /// @brief Current history length.
    /// @return Number of retained samples.
    int n_samples() const { return count_; }

  private:
    md::ConstPotBO* conp_;
    int every_;
    std::vector<double> history_;
    std::size_t start_ = 0;
    int count_ = 0;
    mutable double mean_ = 0;
    mutable bool mean_valid_ = false;
};

} // namespace cpu
} // namespace ATV
