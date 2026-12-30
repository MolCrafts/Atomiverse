#pragma once

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include <array>
#include <string>
#include <vector>

namespace ATV::cpu
{
/// @brief Coordination-dependent two-body D3 for atomic systems in metal units.
/// Uses the original H through Pu reference states on a single rank.
class DispersionD3 final : public Potential, public NeighborConsumer
{
  public:
    /// @brief Select a PBE dispersion fit and two hard cutoffs.
    /// @param damping One of bj, zero, bjm or zerom.
    /// @param functional Functional name (pbe).
    /// @param cutoff Dispersion cutoff in angstrom.
    /// @param cn_cutoff Inclusive coordination cutoff in angstrom, at most cutoff.
    /// The list reach including skin must exceed this radius. The coordination
    /// derivative vanishes at equality with this cutoff.
    explicit DispersionD3(std::string damping = "bj", const std::string& functional = "pbe", double cutoff = 12,
                          double cn_cutoff = 6);
    /// @return Damping fit name.
    [[nodiscard]] const std::string& damping() const { return damping_; }
    /// @return Functional name.
    [[nodiscard]] static const char* functional() { return "pbe"; }
    /// @return Coordination cutoff in angstrom.
    [[nodiscard]] double cn_cutoff() const { return cn_cutoff_; }
    /// @return Dispersion cutoff in angstrom, excluding skin.
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }
    [[nodiscard]] std::string name() const override { return "dispersion/d3"; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

  private:
    struct Site
    {
        int element, nearest;
        double cn, norm, adjoint;
        std::array<double, 5> weight, derivative;
    };
    struct Pair
    {
        double radius, q, bj6, bj8;
    };
    struct Projection;
    void normalize_weights();
    void project(Projection& projection, int i, int partner) const;
    static double interpolate(const Projection& projection, Site& a, Site& b, double radial);

    std::string damping_;
    double cutoff_, cn_cutoff_;
    std::vector<Site> sites_;
    std::vector<Pair> pairs_;
};
} // namespace ATV::cpu
