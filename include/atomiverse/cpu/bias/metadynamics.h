/// @file cpu/bias/metadynamics.h
/// @brief Well-tempered multi-CV metadynamics Bias (CPU).
///
/// History-dependent bias on \(\mathbf{s}\in\mathbb{R}^{n}\):
/// \[
/// V(\mathbf{s})=\sum_k h_k\exp\Big(-\sum_\alpha\frac{(s_\alpha-s_{k\alpha})^2}
/// {2\sigma_\alpha^2}\Big),\quad
/// h_k=h_0\exp\!\Big(-\frac{V(\mathbf{s}_k)}{(γ-1)k_BT}\Big).
/// \]
/// Forces: \(F_i=-\sum_\alpha(\partial V/\partial s_\alpha)(\partial s_\alpha/\partial x_i)\).
///
/// Laio & Parrinello, *PNAS* **99**, 12562 (2002); Barducci, Bussi, Parrinello,
/// *Phys. Rev. Lett.* **100**, 020603 (2008). Use run energy, native CV units and run temperature.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "atomiverse/cpu/bias/collective_variable.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::bias
{

/// @brief N-dimensional well-tempered metadynamics Bias.
class Metadynamics : public cpu::Bias
{
  public:
    /// @brief Start a joint history in top-level, single-rank Verlet MD.
    /// Production calls 1 + pace, 1 + 2 pace, ... deposit. Setup and trials only read history.
    /// @param cvs Ordered owned coordinates. Use whole positions for custom gradients and RMSD.
    /// @param height Positive initial height in run energy units.
    /// @param sigma Positive widths in matching CV units (length or radians, angstroms for RMSD).
    /// @param temperature Positive temperature in run units.
    /// @param bias_factor Dimensionless factor at least one. One selects constant heights.
    /// @param pace Positive production calls between hills.
    Metadynamics(std::vector<std::unique_ptr<CollectiveVariable>> cvs, double height, std::vector<double> sigma,
                 double temperature, double bias_factor = 10.0, BigInt pace = 10);
    Metadynamics(Metadynamics&&) noexcept;
    Metadynamics(const Metadynamics&) = delete;
    Metadynamics& operator=(const Metadynamics&) = delete;
    Metadynamics& operator=(Metadynamics&&) = delete;
    ~Metadynamics() override;

    /// @return Diagnostic name.
    [[nodiscard]] std::string name() const override { return "metadynamics"; }
    /// @brief Resolve the coordinates and clear history.
    /// @param ctx Initial Frame and run units.
    void build(const BuildContext& ctx) override;
    /// @brief Add energy and requested forces and virial.
    /// @param ctx Current Frame and output requests.
    void launch(const LaunchContext& ctx) override;
    /// @brief Release the trajectory while preserving final diagnostics.
    /// @param ctx Ending trajectory.
    void destroy(const DestroyContext& ctx) override;

    /// @return Number of coordinates per hill.
    [[nodiscard]] std::size_t ndim() const { return cvs_.size(); }
    /// @param axis Zero-based coordinate index.
    /// @return Coordinate owned by this bias.
    [[nodiscard]] const CollectiveVariable& cv(std::size_t axis) const { return *cvs_.at(axis); }
    /// @return Initial height in run energy units.
    [[nodiscard]] double height() const { return h0_; }
    /// @return Widths in CV units.
    [[nodiscard]] const std::vector<double>& sigma() const { return sigma_; }
    /// @return Sampling temperature in run units.
    [[nodiscard]] double temperature() const { return temperature_; }
    /// @return Dimensionless tempering factor.
    [[nodiscard]] double bias_factor() const { return gamma_; }
    /// @return Production calls per interval.
    [[nodiscard]] BigInt pace() const { return pace_; }
    /// @return Number of hills since the last build.
    [[nodiscard]] std::size_t n_hills() const { return heights_.size(); }
    /// @return Flat centers in CV units, one contiguous vector per hill.
    [[nodiscard]] const std::vector<double>& centers() const { return centers_; }
    /// @return Deposited heights in run energy units.
    [[nodiscard]] const std::vector<double>& heights() const { return heights_; }
    /// @return Most recent coordinate vector in CV units.
    [[nodiscard]] const std::vector<double>& last_cv() const { return last_s_; }
    /// @return Updated bias in run energy units.
    [[nodiscard]] double last_bias_energy() const { return last_u_; }

  private:
    [[nodiscard]] bool requires_md_history() const override { return true; }
    void reserve_history(BigInt launches) override;
    void invalidate_inputs(InputChange change, const BuildContext& ctx) override;
    void update(bool derivatives, bool deposit);
    void apply(const LaunchContext& ctx) const;

    std::vector<std::unique_ptr<CollectiveVariable>> cvs_;
    double h0_;
    std::vector<double> sigma_;
    double temperature_, gamma_;
    BigInt pace_;
    const Context* owner_ = nullptr;
    BigInt step_ = 0;
    double tempering_energy_ = 0;
    std::vector<double> centers_, heights_;
    struct Scratch;
    std::vector<Scratch> scratch_;
    std::vector<double> z_, moment_, last_s_;
    double last_u_ = 0;
};

} // namespace ATV::cpu::bias
