/// @file cpu/potentials/pair_local_density.h
/// @brief Type-selective local-density embedding.
#pragma once

#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include <map>
#include <tuple>
#include <vector>

namespace ATV::cpu
{
/// @brief Sanyal–Shell density windows for local systems, including periodic images.
class PairLocalDensity final : public PairPotential
{
  public:
    /// @brief Inner and outer lengths, center and neighbor type IDs, dimensionless
    /// density bounds and uniformly spaced energies in run units.
    using Window = std::tuple<double, double, std::vector<int>, std::vector<int>, double, double, std::vector<double>>;

    /// @brief Fit a cubic with zero endpoint derivatives for each window.
    /// @param windows One or more independent windows in run units.
    explicit PairLocalDensity(std::vector<Window> windows);

    /// @brief Input coefficients in channel order.
    /// @return Windows in the run's units.
    [[nodiscard]] const std::vector<Window>& windows() const { return windows_; }
    /// @brief Contributions to the last pair energy.
    /// @return Sum over owned centers per window in run energy units.
    [[nodiscard]] const std::vector<double>& channel_energies() const { return energies_; }

    [[nodiscard]] std::string name() const override { return "local/density"; }
    /// @brief Require the complete Frame so every density contribution has a local owner.
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    void build(const BuildContext& ctx) override;

  private:
    struct Cubic
    {
        double a, b, c, d;
    };
    struct Table
    {
        double inverse_step;
        std::vector<Cubic> intervals;
    };
    struct Contact
    {
        double low, high, inverse_width;
        std::size_t channel;
        bool to_i, to_j;
    };
    struct Gradient;
    void index_types();
    void compute(const LaunchContext& ctx) override;
    md::PairRows accumulate(const Frame& frame, const PairList& list, const int* owner);
    void embed(int count);

    std::vector<Window> windows_;
    std::vector<Table> tables_;
    std::vector<double> energies_;
    std::map<int, std::size_t> types_;
    std::vector<std::vector<std::size_t>> centers_;
    std::vector<std::vector<Contact>> contacts_;
    std::vector<std::size_t> group_;
    std::vector<double> sites_;
    std::vector<int> counts_, partners_;
    md::PairLoop loop_;
};
} // namespace ATV::cpu
