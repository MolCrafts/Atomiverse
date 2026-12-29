/// @file cpu/potentials/pair_e3b.h
/// @brief Explicit three-body correction for tagged water.
#pragma once

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/potentials/internal/tip4p_sites.h"
#include <array>
#include <vector>

namespace ATV::cpu
{
/// @brief Additive E3B water correction. Hydrogen tags must follow their oxygen tag consecutively.
class PairE3B final : public PairPotential
{
  public:
    /// @brief Choose a published parameter set for real or metal units.
    /// @param oxygen Oxygen type ID.
    /// @param hydrogen Hydrogen type ID.
    /// @param preset Publication year, 2011 or 2015.
    PairE3B(int oxygen, int hydrogen, int preset);

    /// @brief Supply all coefficients in the run's units.
    /// @param oxygen Oxygen type ID.
    /// @param hydrogen Hydrogen type ID.
    /// @param ea Double donation coefficient [energy].
    /// @param eb Chain coefficient [energy].
    /// @param ec Double acceptance coefficient [energy].
    /// @param e2 Two-body prefactor [energy].
    /// @param k3 Contact decay [inverse length].
    /// @param k2 Oxygen pair decay [inverse length].
    /// @param rs Start of contact switching [length].
    /// @param rc3 Contact cutoff [length].
    /// @param rc2 Sharp oxygen pair cutoff [length].
    /// @param bond_bound Maximum instantaneous O-H distance [length].
    PairE3B(int oxygen, int hydrogen, double ea, double eb, double ec, double e2, double k3, double k2, double rs,
            double rc3, double rc2, double bond_bound);

    /// @brief Last oxygen pair contribution.
    /// @return Energy in run units.
    [[nodiscard]] double two_body_energy() const { return two_body_; }
    /// @brief Last double donation contribution.
    /// @return Energy in run units.
    [[nodiscard]] double donor_energy() const { return donor_; }
    /// @brief Last donor-acceptor chain contribution.
    /// @return Energy in run units.
    [[nodiscard]] double chain_energy() const { return chain_; }
    /// @brief Last double acceptance contribution.
    /// @return Energy in run units.
    [[nodiscard]] double acceptor_energy() const { return acceptor_; }

    [[nodiscard]] std::string name() const override { return "e3b"; }
    [[nodiscard]] bool requires_tag_index() const override { return true; }
    void build(const BuildContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    struct Cursor
    {
        int row, offset;
    };
    void prepare_sites(const Frame& frame, const PairList& list);
    template <typename Visit>
    void for_each_pair(const LaunchContext& ctx, Cursor start, const Visit& visit) const;
    struct Water
    {
        Vec3 bond[2];
        double accepted = 0;
        double donated[2]{};
    };
    struct Contact
    {
        double weight, gradient;
    };
    struct WaterPair
    {
        int i, j;
        std::array<double, 3> displacement;
        Contact forward[2], reverse[2];
    };
    [[nodiscard]] Contact contact(const Vec3& d) const;

    int oxygen_, hydrogen_;
    double ea_, eb_, ec_, e2_, k3_, k2_, rs_, rc3_, rc2_, bound_;
    bool published_ = false;
    double scale_ = 1;
    double two_body_ = 0, donor_ = 0, chain_ = 0, acceptor_ = 0;
    internal::WaterTags tags_;
    std::vector<Water> waters_;
    std::vector<WaterPair> cache_;
};
} // namespace ATV::cpu
