/// @brief Periodic bending with an explicit damped Buckingham endpoint interaction.
#pragma once

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/potentials/angle.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include <array>
#include <map>
#include <utility>
#include <vector>

namespace ATV::cpu
{
/// @brief K(1 + cos(nθ − φ)) plus one damped 1–3 term per listed angle.
/// The bend contributes to angle energy, the endpoint term to pair energy.
/// Exclude ordinary 1–3 dispersion separately when combining evaluators.
class AngleCosineBuck6D final : public AnglePotential, public NeighborConsumer
{
  public:
    /// @brief Unordered endpoint type pairs mapped to A, κ, C, D and cutoff.
    using TypePairs = std::map<std::pair<int, int>, std::array<double, 5>>;
    /// @brief Supply complete tables indexed from zero, in run units.
    /// @param K Angular amplitudes [energy].
    /// @param n Positive integral multiplicities.
    /// @param phase Angular phases [radians].
    /// @param coeffs Endpoint rows [energy, inverse length, energy × length⁶, length¹⁴, length].
    /// @param smooth Fraction of the cutoff at which switching starts [0,1]. One disables switching.
    /// @param energy_shift Subtract the cutoff energy for unswitched rows.
    AngleCosineBuck6D(std::vector<double> K, std::vector<int> n, std::vector<double> phase, TypePairs coeffs,
                      double smooth = 1., bool energy_shift = false);

    /// @brief Angular amplitudes [energy].
    [[nodiscard]] const auto& K() const noexcept { return k_; }
    /// @brief Multiplicities per angle type.
    [[nodiscard]] const auto& n() const noexcept { return n_; }
    /// @brief Angular phases [radians].
    [[nodiscard]] const auto& phase() const noexcept { return phase_; }
    /// @brief Input endpoint rows in run units.
    [[nodiscard]] const TypePairs& coeffs() const noexcept { return coeffs_; }
    /// @brief Switch onset as a fraction of cutoff.
    [[nodiscard]] double smooth() const noexcept { return smooth_; }
    /// @brief Whether a cutoff energy shift was requested.
    [[nodiscard]] bool energy_shift() const noexcept { return shift_; }
    /// @brief Largest endpoint cutoff [length].
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    [[nodiscard]] std::string name() const override { return "cosine_buck6d_angle"; }
    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  private:
    struct Endpoint
    {
        double a, kappa, c, damping, cutoff_sq, start, inverse_width, offset;
        [[nodiscard]] std::pair<double, double> radial(double r2) const;
    };
    void compute(const LaunchContext& ctx) override;
    std::vector<double> k_;
    std::vector<int> n_;
    std::vector<double> phase_;
    TypePairs coeffs_;
    double smooth_;
    bool shift_;
    double cutoff_ = 0;
    std::size_t width_ = 0;
    std::vector<Endpoint> table_;
    std::vector<std::pair<double, double>> rotation_;
    md::BondedTupleCache cache_;
    const PairList* list_ = nullptr;
    unsigned long long version_ = 0;
    std::vector<unsigned char> candidate_;
};
} // namespace ATV::cpu
