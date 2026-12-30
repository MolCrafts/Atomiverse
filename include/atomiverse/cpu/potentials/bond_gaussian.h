#pragma once

#include "atomiverse/cpu/potentials/bond.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"

#include <array>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ATV::cpu
{
/// @brief Boltzmann inversion of a Gaussian mixture fitted to bond lengths.
/// Each peak contributes A exp(−2((r−r₀)/w)²)/(w√(π/2)) to the dimensionless
/// sum S. The bond energy is −kBT log S. Coincident endpoints have zero force.
class BondGaussian final : public Bond
{
  public:
    /// @brief Fitted temperature and the absolute (A, w, r₀) triples for one type.
    using Row = std::pair<double, std::vector<std::array<double, 3>>>;

    /// @brief Supply one mixture per zero-based bond type.
    /// @param rows T in run temperature units and A, w, r₀ in run length units.
    /// @throws std::invalid_argument for empty tables or nonpositive or nonfinite parameters.
    explicit BondGaussian(std::vector<Row> rows);

    /// @brief Inspect the original fits.
    /// @return Temperatures and peak triples in input order and units.
    [[nodiscard]] const std::vector<Row>& rows() const noexcept { return rows_; }
    /// @brief Identify the component.
    /// @return Gaussian bond style name.
    [[nodiscard]] std::string name() const override { return "gaussian_bond"; }
    /// @brief Request current positions, stable tags and reverse forces.
    /// @return Fields exchanged on ghost rows.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override { return base_fields::kEngine; }
    /// @brief Convert fitted temperatures and reserve topology and force storage.
    /// @param ctx Frame and runtime with the run's units.
    void build(const BuildContext& ctx) override;
    /// @brief Release resolved bonds.
    /// @param ctx Frame and runtime at teardown.
    void destroy(const DestroyContext& ctx) override;

  private:
    struct Peak
    {
        double center, inverse_square, height, log_height;
    };
    struct Mixture
    {
        std::vector<Peak> peaks;
        double thermal_energy = 0;
    };
    std::vector<Row> rows_;
    std::vector<Mixture> mixtures_;
    md::BondedTupleCache cache_;

    [[nodiscard]] std::pair<double, double> scaled_sum(int type, double r, bool derivative) const;
    void compute(const LaunchContext& ctx) override;
};
} // namespace ATV::cpu
