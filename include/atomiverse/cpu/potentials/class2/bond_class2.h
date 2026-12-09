#pragma once
#include "atomiverse/cpu/potentials/bond.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/potentials/class2/coefficients.h"

namespace ATV::cpu {
/// @brief LAMMPS class2 bond with per-type physical coefficients.
class BondClass2 final : public Bond {
  public:
    /// @param rows Coefficients in run units keyed by original topology type ID.
    explicit BondClass2(std::vector<BondClass2Coeff> rows);
    std::string name() const override { return "bond/class2"; }
    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext&) override { cache_.clear(); }

  private:
    void compute(const LaunchContext& ctx) override;
    std::vector<BondClass2Coeff> rows_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
