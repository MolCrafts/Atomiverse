#pragma once

#include "atomiverse/cpu/potentials/bond.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"

#include <algorithm>
#include <string>
#include <vector>

namespace ATV::cpu
{
/// @brief FENE spring with a generalized n–m core, truncated without a shift at r0.
///
/// For q = 1 − (r/R0)² below 0.02 both spring energy and force use 0.02.
/// A bond with q ≤ −0.21 or coincident endpoints raises an error.
class BondFeneNM final : public Bond
{
  public:
    /// @brief Supply equally sized, nonempty tables indexed by zero-based bond type in run units.
    /// @param K Spring constants [energy/length²], positive.
    /// @param R0 Extension scales [length], positive.
    /// @param E0 Well depths [energy], nonnegative.
    /// @param r0 Core minima and cutoffs [length], positive.
    /// @param n First positive dimensionless exponent, distinct from m.
    /// @param m Second positive dimensionless exponent.
    BondFeneNM(const std::vector<double>& K, const std::vector<double>& R0, const std::vector<double>& E0,
               const std::vector<double>& r0, const std::vector<double>& n, const std::vector<double>& m);

    /// @brief Read K in bond type order.
    /// @return Spring constants [energy/length²], positive.
    [[nodiscard]] std::vector<double> K() const { return column(&Coeff::K); }
    /// @brief Read R0 in bond type order.
    /// @return Extension scales [length], positive.
    [[nodiscard]] std::vector<double> R0() const { return column(&Coeff::R0); }
    /// @brief Read E0 in bond type order.
    /// @return Well depths [energy], nonnegative.
    [[nodiscard]] std::vector<double> E0() const { return column(&Coeff::E0); }
    /// @brief Read r0 in bond type order.
    /// @return Core minima and cutoffs [length], positive.
    [[nodiscard]] std::vector<double> r0() const { return column(&Coeff::r0); }
    /// @brief Read n in bond type order.
    /// @return First positive dimensionless exponent, distinct from m.
    [[nodiscard]] std::vector<double> n() const { return column(&Coeff::n); }
    /// @brief Read m in bond type order.
    /// @return Second positive dimensionless exponent.
    [[nodiscard]] std::vector<double> m() const { return column(&Coeff::m); }

    /// @brief Component identifier.
    /// @return The generalized FENE style name.
    [[nodiscard]] std::string name() const override { return "fene_nm_bond"; }

    /// @brief Reserve bond tuples and force buffers.
    /// @param ctx Frame and runtime at setup.
    void build(const BuildContext& ctx) override;

    /// @brief Release resolved bond tuples.
    /// @param ctx Frame and runtime at teardown.
    void destroy(const DestroyContext& ctx) override;

  private:
    struct Coeff
    {
        double K, R0, E0, r0, n, m;
        double extension2, cutoff2, spring, gap;
    };
    std::vector<Coeff> coeffs_;
    md::BondedTupleCache cache_;

    [[nodiscard]] std::vector<double> column(double Coeff::* member) const
    {
        std::vector<double> result(coeffs_.size());
        std::ranges::transform(coeffs_, result.begin(), member);
        return result;
    }

    void compute(const LaunchContext& ctx) override;
};
} // namespace ATV::cpu
