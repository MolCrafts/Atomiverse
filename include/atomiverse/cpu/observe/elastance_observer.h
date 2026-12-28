/// @file cpu/observe/elastance_observer.h
/// @brief Integral capacitance and elastance \(\mathrm{cond}(A)\) debug observer.
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/observer.h"

namespace ATV::cpu
{

namespace md
{
class ConstPotBO;
}

/// @brief Samples \(\kappa(A)\) and integral \(C=|Q|/|\Delta\Psi|\) from ConstPotBO.
class ElastanceObserver : public cpu::Observer
{
  public:
    /// @brief Observe a solver registered earlier on the driver.
    /// @param conp Borrowed solver that outlives this observer.
    explicit ElastanceObserver(md::ConstPotBO* conp) : conp_(conp)
    {
        if (!conp_)
            throw std::invalid_argument("ElastanceObserver: null ConstPotBO");
    }

    [[nodiscard]] std::string name() const override { return "elastance_observer"; }

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::end_of_step, +25)};
    }

    /// @brief Identify the borrowed charge source for driver registration.
    /// @return Solver that must be registered on the same driver.
    [[nodiscard]] const md::ConstPotBO* solver() const { return conp_; }

    /// @brief Reserve workspace after the solver has assembled its matrix.
    /// @param ctx Driver setup state.
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    /// @brief Spectral condition of elastance, restricted to neutral modes for slabs.
    /// @return Largest over smallest eigenvalue, dimensionless.
    [[nodiscard]] double last_condition() const { return last_cond_; }
    /// @brief Last integral capacitance.
    /// @return Absolute last-group charge over absolute voltage difference [e/V].
    [[nodiscard]] double last_capacitance() const { return last_C_; }

  private:
    md::ConstPotBO* conp_ = nullptr;
    std::vector<double> matrix_, eigenvalues_, work_;
    std::size_t generation_ = 0;
    double last_cond_ = 0.0;
    double last_C_ = 0.0;
};

} // namespace ATV::cpu
