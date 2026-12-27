#pragma once
#include "atomiverse/cpu/potentials/pair.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include <array>
#include <vector>

namespace ATV::cpu {
/// @brief Screened nuclear repulsion using atoms.atomic_number (1–118).
class PairZBL final : public PairPotential {
  public:
    /// @brief Switch ZBL smoothly to zero in physical or referenced units.
    /// @param inner Positive switch onset [run length].
    /// @param outer Cutoff greater than inner [run length].
    PairZBL(double inner, double outer);
    /// @brief Identify the style.
    /// @return LAMMPS style name.
    std::string name() const override { return "zbl"; }
    /// @brief Request stable nuclear identities.
    /// @return Required ghost fields.
    std::span<const GhostField> declare_ghosts() const override;
    /// @brief Prepare screening and switch coefficients.
    /// @param ctx Runtime units and workspace.
    void build(const BuildContext& ctx) override;

  private:
    struct Entry {
        double scale, inverse_length, a, b, c;
    };
    static constexpr int stride = 119;
    double inner_;
    std::vector<Entry> table_;
    md::PairLoop loop_;
    void compute(const LaunchContext& ctx) override;
};
} // namespace ATV::cpu
