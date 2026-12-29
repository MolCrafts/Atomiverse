/// @file cpu/potentials/pair_e3b.h
/// @brief Explicit three-body correction for tagged water.
#pragma once

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/potentials/internal/tip4p_sites.h"
#include <array>
#include <optional>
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

    /// @brief Oxygen type ID.
    /// @return Oxygen type ID.
    [[nodiscard]] int type_O() const { return oxygen_; }
    /// @brief Hydrogen type ID.
    /// @return Hydrogen type ID.
    [[nodiscard]] int type_H() const { return hydrogen_; }
    /// @brief Publication year or no value for explicit coefficients.
    /// @return 2011, 2015 or std::nullopt.
    [[nodiscard]] std::optional<int> preset() const { return preset_; }
    /// @brief Double donation coefficient.
    /// @return Value in kJ/mol for presets or in run units for explicit coefficients.
    [[nodiscard]] double ea() const { return ea_; }
    /// @brief Chain coefficient.
    /// @return Value in kJ/mol for presets or in run units for explicit coefficients.
    [[nodiscard]] double eb() const { return eb_; }
    /// @brief Double acceptance coefficient.
    /// @return Value in kJ/mol for presets or in run units for explicit coefficients.
    [[nodiscard]] double ec() const { return ec_; }
    /// @brief Oxygen pair prefactor.
    /// @return Value in kJ/mol for presets or in run units for explicit coefficients.
    [[nodiscard]] double e2() const { return e2_; }
    /// @brief Contact decay.
    /// @return Value in inverse Å for presets or in run units for explicit coefficients.
    [[nodiscard]] double k3() const { return k3_; }
    /// @brief Oxygen pair decay.
    /// @return Value in inverse Å for presets or in run units for explicit coefficients.
    [[nodiscard]] double k2() const { return k2_; }
    /// @brief Contact switch start.
    /// @return Value in Å for presets or in run units for explicit coefficients.
    [[nodiscard]] double rs() const { return rs_; }
    /// @brief Contact cutoff.
    /// @return Value in Å for presets or in run units for explicit coefficients.
    [[nodiscard]] double rc3() const { return rc3_; }
    /// @brief Oxygen pair cutoff.
    /// @return Value in Å for presets or in run units for explicit coefficients.
    [[nodiscard]] double rc2() const { return rc2_; }
    /// @brief Maximum O-H length.
    /// @return Value in Å for presets or in run units for explicit coefficients.
    [[nodiscard]] double bond_bound() const { return bound_; }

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
    using Positions = std::array<const StorageReal*, 3>;
    void prepare_sites(const Frame& frame, const PairList& list, const Positions& positions);
    template <typename Visit>
    void for_each_pair(const LaunchContext& ctx, const Positions& positions, Cursor start, const Visit& visit) const;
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
    [[nodiscard]] inline Contact contact(const Vec3& d) const;

    int oxygen_, hydrogen_;
    double ea_, eb_, ec_, e2_, k3_, k2_, rs_, rc3_, rc2_, bound_;
    std::optional<int> preset_;
    double scale_ = 1;
    double two_body_ = 0, donor_ = 0, chain_ = 0, acceptor_ = 0;
    internal::WaterTags tags_;
    std::vector<Water> waters_;
    std::vector<WaterPair> cache_;
};
} // namespace ATV::cpu
