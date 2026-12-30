#pragma once

#include "atomiverse/cpu/potentials/bond.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"

#include <string>
#include <vector>

namespace ATV::cpu
{
/// @brief Shifted harmonic bond with energy −Umin at r0 and zero at rc before truncation.
///
/// E = K [(r − r0)² − (r0 − rc)²], K = Umin / (r0 − rc)².
/// At coincidence the energy is retained and the force is zero.
class BondHarmonicShift final : public Bond
{
  public:
    /// @brief Supply finite parameters indexed by zero-based bond type in run units.
    /// @param Umin Signed well depths [energy], with no extra half factor.
    /// @param r0 Stationary distances [length].
    /// @param rc Zero crossings [length], distinct from r0 in each row.
    /// @param truncate Disable energy and force only for r > rc, preserving the topology.
    /// @throws std::invalid_argument For empty or mismatched tables or invalid derived coefficients.
    BondHarmonicShift(std::vector<double> Umin, std::vector<double> r0, std::vector<double> rc, bool truncate = false);

    /// @brief Read the signed well depths.
    /// @return Per-type Umin [energy].
    [[nodiscard]] const std::vector<double>& Umin() const { return umin_; }

    /// @brief Read the stationary distances.
    /// @return Per-type r0 [length].
    [[nodiscard]] const std::vector<double>& r0() const { return r0_; }

    /// @brief Read the zero crossings.
    /// @return Per-type rc [length].
    [[nodiscard]] const std::vector<double>& rc() const { return rc_; }

    /// @brief Query the range of the potential.
    /// @return True if bonds longer than rc are inactive.
    [[nodiscard]] bool truncate() const { return truncate_; }

    /// @brief Component identifier.
    /// @return The shifted harmonic bond style name.
    [[nodiscard]] std::string name() const override { return "harmonic_shift_bond"; }

    /// @brief Reserve resolved tuples and force buffers.
    /// @param ctx Frame and runtime at setup.
    void build(const BuildContext& ctx) override;

    /// @brief Release resolved tuples.
    /// @param ctx Frame and runtime at teardown.
    void destroy(const DestroyContext& ctx) override;

  private:
    struct Coeff
    {
        double stiffness;
        double gap_squared;
    };
    std::vector<double> umin_, r0_, rc_;
    bool truncate_;
    std::vector<Coeff> coeffs_;
    md::BondedTupleCache cache_;

    void compute(const LaunchContext& ctx) override;
};
} // namespace ATV::cpu
