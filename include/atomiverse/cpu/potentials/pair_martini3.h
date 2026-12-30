#pragma once

#include <array>
#include <span>
#include <string>
#include <vector>

#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/core/lj_type_table.h"
#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"

namespace ATV::cpu
{
/// @brief Martini 3 shifted 12-6 and fixed-charge reaction field on one half list.
/// Excludes direct bonds only. The Frame supplies compact type indices and charges.
class PairMartini3 final : public PairPotential
{
  public:
    /// @brief Compile the symmetric pair table and dielectric boundary.
    /// @param coeffs One row per unordered pair, in run energy and length units.
    /// @param cutoff Common truncation radius [run length].
    /// @param coulomb Coulomb constant divided by the interior dielectric [energy length / charge²].
    /// @param ratio Exterior to interior dielectric ratio, positive or infinity.
    PairMartini3(const std::vector<LJTypeCoeff>& coeffs, double cutoff, double coulomb, double ratio);
    [[nodiscard]] std::string name() const override { return "martini3"; }
    /// @brief Report storage for the resolved coefficients and filtered neighbor rows.
    /// @return Bytes occupied by the pair table and exclusion cache.
    [[nodiscard]] std::size_t memory_bytes() const override
    {
        return table_.pairs().size() * sizeof(LJPairCoeff) + special_.memory_bytes();
    }
    [[nodiscard]] bool trial_invariant() const override { return true; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields{GhostField::read_stable(kAtom_type, "PairMartini3"),
                                           GhostField::read_stable(kAtom_charge, "PairMartini3")};
        return fields;
    }
    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    LJTypeTable table_;
    double coulomb_;
    double krf_;
    double crf_;
    internal::SpecialPairRows special_;
    md::PairLoop loop_;
};
} // namespace ATV::cpu
