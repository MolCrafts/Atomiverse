/// @file cpu/potentials/dihedral_multi_harmonic.h
/// @brief DihedralMultiHarmonic — V = Σₙ Cₙ cosⁿ(φ) (CPU).
#pragma once

#include <string>
#include <vector>

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/dihedral.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV::cpu
{

class DihedralMultiHarmonic : public Dihedral
{
  public:
    /// @param Cn Coefficients per dihedral type. Cn[type] = {C0, C1, C2, ...}.
    explicit DihedralMultiHarmonic(std::vector<std::vector<double>> Cn);

    [[nodiscard]] std::string name() const override { return "multi_harmonic_dihedral"; }

    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    friend class ATV::cpu::internal::BondedTypes;
    std::vector<std::vector<double>> Cn_;
    /// Per-type "any nonzero coefficient" flag — an all-zero type (the other
    /// member of a hybrid dihedral split owns it) is skipped in the hot loop.
    std::vector<char> active_;

    /// @brief Resolved-tuple cache; rebuilt on migration / halo full rebuild.
    md::BondedTupleCache cache_;
};

} // namespace ATV::cpu
