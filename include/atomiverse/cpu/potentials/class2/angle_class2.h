#pragma once
#include "atomiverse/cpu/potentials/angle.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/potentials/class2/coefficients.h"

namespace ATV::cpu
{
/// @brief Class2 angle with per-type physical coefficients.
class AngleClass2 final : public Angle
{
  public:
    /// @brief Construct the evaluator from topology-type coefficients.
    /// @param rows Coefficients in run units keyed by original topology type ID.
    explicit AngleClass2(std::vector<AngleClass2Coeff> rows);
    [[nodiscard]] std::string name() const override { return "angle/class2"; }
    /// @brief Validated rows sorted by topology type ID.
    /// @return Validated coefficient rows in run units.
    [[nodiscard]] const std::vector<AngleClass2Coeff>& rows() const { return rows_; }
    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& /*ctx*/) override { cache_.clear(); }

  private:
    friend class ATV::cpu::internal::BondedTypes;
    void compute(const LaunchContext& ctx) override;
    std::vector<AngleClass2Coeff> rows_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
