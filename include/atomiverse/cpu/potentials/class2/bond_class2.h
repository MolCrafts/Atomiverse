#pragma once
#include "atomiverse/cpu/potentials/bond.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/potentials/class2/coefficients.h"

namespace ATV::cpu
{
/// @brief Class2 bond with per-type physical coefficients.
class BondClass2 final : public Bond
{
  public:
    /// @brief Construct the evaluator from topology-type coefficients.
    /// @param rows Coefficients in run units keyed by original topology type ID.
    explicit BondClass2(std::vector<BondClass2Coeff> rows);
    [[nodiscard]] std::string name() const override { return "bond/class2"; }
    /// @brief Validated rows sorted by topology type ID.
    /// @return Validated coefficient rows in run units.
    [[nodiscard]] const std::vector<BondClass2Coeff>& rows() const { return rows_; }
    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& /*ctx*/) override { cache_.clear(); }

  private:
    friend class ATV::cpu::internal::BondedTypes;
    void compute(const LaunchContext& ctx) override;
    std::vector<BondClass2Coeff> rows_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
