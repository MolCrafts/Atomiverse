/// @file cpu/bias/metadynamics_1d.h
/// @brief Well-tempered 1D metadynamics Bias (CPU).
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/physical_units.h"
#include "atomiverse/cpu/bias/collective_variable.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::bias
{

class RmsdCV;

namespace internal
{
struct Tuple;
}

/// @brief Detached Gaussian history and deposition clock for one tagged collective variable.
class MetadynamicsHistory1D
{
  public:
    /// @brief Reconstruct a checkpoint from its primitive fields.
    /// @param centers Ordered coordinates in CV units.
    /// @param heights Actual deposited heights in run energy units.
    /// @param sigma Common width in CV units, including before the first deposit.
    /// @param height Initial height in run energy units.
    /// @param temperature Sampling temperature in run units.
    /// @param bias_factor Dimensionless tempering factor, one for constant height.
    /// @param pace Production calls between deposits.
    /// @param production_calls Completed production calls, excluding setup and trials.
    /// @param cv_kind One of distance, angle or dihedral.
    /// @param tags Ordered atom tags defining the CV.
    /// @param units_style Prepared unit profile.
    /// @param reference Optional reduced-unit identity and SI mass, length and energy.
    /// @param periodic Use nearest-image differences for dihedral hills.
    MetadynamicsHistory1D(std::vector<double> centers, std::vector<double> heights, double sigma, double height,
                          double temperature, double bias_factor, int pace, BigInt production_calls,
                          std::string cv_kind, std::vector<TagInt> tags, std::string units_style,
                          std::optional<units::ReducedReference> reference = std::nullopt, bool periodic = false);

    /// @return Ordered hill coordinates in CV units.
    [[nodiscard]] const std::vector<double>& centers() const { return centers_; }
    /// @return Ordered deposited heights in run energy units.
    [[nodiscard]] const std::vector<double>& heights() const { return heights_; }
    /// @return One width per deposited hill in CV units.
    [[nodiscard]] std::vector<double> widths() const { return std::vector<double>(centers_.size(), sigma_); }
    /// @return Common width in CV units.
    [[nodiscard]] double sigma() const { return sigma_; }
    /// @return Initial height in run energy units.
    [[nodiscard]] double height() const { return height_; }
    /// @return Sampling temperature in run units.
    [[nodiscard]] double temperature() const { return temperature_; }
    /// @return Dimensionless tempering factor.
    [[nodiscard]] double bias_factor() const { return bias_factor_; }
    /// @return Production calls between deposits.
    [[nodiscard]] int pace() const { return pace_; }
    /// @return Completed production calls.
    [[nodiscard]] BigInt production_calls() const { return production_calls_; }
    /// @return Remainder of the production clock modulo pace.
    [[nodiscard]] BigInt phase() const { return production_calls_ % pace_; }
    /// @return Tagged coordinate kind.
    [[nodiscard]] const std::string& cv_kind() const { return cv_kind_; }
    /// @return Ordered atom identities.
    [[nodiscard]] const std::vector<TagInt>& tags() const { return tags_; }
    /// @return Coordinate units for the centers and width.
    [[nodiscard]] const char* cv_units() const { return cv_kind_ == "distance" ? "length" : "radians"; }
    /// @return Whether torsion differences wrap at a half turn.
    [[nodiscard]] bool periodic() const { return periodic_; }
    /// @return Prepared unit profile.
    [[nodiscard]] const std::string& units_style() const { return units_style_; }
    /// @return Optional LJ identity and SI reference scales.
    [[nodiscard]] const std::optional<units::ReducedReference>& reference() const { return reference_; }

  private:
    std::vector<double> centers_, heights_;
    double sigma_, height_, temperature_, bias_factor_;
    int pace_;
    BigInt production_calls_;
    std::string cv_kind_;
    std::vector<TagInt> tags_;
    std::string units_style_;
    std::optional<units::ReducedReference> reference_;
    bool periodic_;
};

/// @brief History-dependent bias \(V(s)=\sum_k h_k e^{-(s-s_k)^2/2\sigma^2}\).
///
/// Well-tempered height: \(h_k = h_0 \exp(-V(s_k)/((γ-1)k_B T))\).
/// Deposit on production calls 1 + pace, 1 + 2 pace, ... . Setup and trials only read history.
class Metadynamics1D : public cpu::Bias
{
  public:
    /// @brief Bias a single CV in top-level, single-rank MD only.
    /// @param cv Owned collective variable.
    /// @param height Initial hill height h0 [run energy units].
    /// @param sigma Hill width [CV unit]. For RMSD use whole tagged coordinates and a run length unit of Å.
    /// @param temperature T [run units] for well-tempered factor.
    /// @param bias_factor γ ≥ 1 (well-tempered; γ=1 → non-WT constant height).
    /// @param pace Deposit one hill every this many launches (≥ 1).
    /// @param periodic For DihedralCV only, use the nearest displacement in (−π, π] radians.
    Metadynamics1D(std::unique_ptr<CollectiveVariable> cv, double height, double sigma, double temperature,
                   double bias_factor = 10.0, int pace = 10, bool periodic = false);

    /// @brief Whether the bias wraps torsion differences. The measured CV stays signed.
    [[nodiscard]] bool periodic() const { return periodic_; }
    [[nodiscard]] std::string name() const override { return "metadynamics_1d"; }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    /// @brief Export between runs after successful setup of a distance, angle or dihedral.
    /// @return Independent snapshot including the complete production clock.
    [[nodiscard]] MetadynamicsHistory1D history() const;
    /// @brief Queue a single restart before the first build. The build checks the run units.
    /// The restart stays pending until the first successful CV evaluation.
    /// @param history Checkpoint with identical CV, periodicity and bias parameters.
    void set_history(const MetadynamicsHistory1D& history);
    /// @return Number of hills including imported hills.
    [[nodiscard]] std::size_t n_hills() const { return centers_.size(); }
    /// @return Most recent coordinate in CV units.
    [[nodiscard]] double last_cv() const { return last_cv_; }
    /// @return Bias including any new hill in run energy units.
    [[nodiscard]] double last_bias_energy() const { return last_u_; }

  private:
    using Compact = internal::Tuple (*)(const CollectiveVariable&, const Frame&, bool);
    const RmsdCV* rmsd_ = nullptr;
    Compact compact_ = nullptr;
    [[nodiscard]] bool requires_md_history() const override { return true; }
    void reserve_history(BigInt launches) override;
    void invalidate_inputs(InputChange /*unused*/, const BuildContext& /*ctx*/) override;

    std::unique_ptr<CollectiveVariable> cv_;
    double h0_ = 0;
    double sigma_ = 0;
    double temperature_ = 300;
    double gamma_ = 10;
    int pace_ = 10;
    bool periodic_;
    bool built_ = false;
    bool restart_pending_ = false;
    std::string units_style_;
    std::optional<units::ReducedReference> reference_;
    BigInt step_ = 0;
    // Match the checkpoint layout so both directions copy contiguous columns.
    std::vector<double> centers_, heights_;
    std::vector<double> grad_;
    double last_cv_ = 0;
    double last_u_ = 0;
};

} // namespace ATV::cpu::bias
