#pragma once
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/cpu/component/long_range_protocol.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/internal/tip4p_sites.h"
#include "atomiverse/cpu/potentials/special_scale.h"
#include <array>
#include <cmath>

namespace ATV::cpu {
/// @brief Shiftable O-O LJ and screened M-site Coulomb for local periodic water.
class PairLJCutTip4pLong final : public Potential,
                                 public NeighborConsumer,
                                 public LongRangeParticipant {
  public:
    /// @brief Construct the real part of lj/cut/tip4p/long.
    /// @param oxygen Oxygen type ID.
    /// @param hydrogen Hydrogen type ID (tags O+1 and O+2).
    /// @param d Equilibrium OM length in run units.
    /// @param oh Equilibrium OH length in run units.
    /// @param angle Equilibrium HOH angle in radians.
    /// @param epsilon OO well depth in run energy units.
    /// @param sigma OO zero crossing in run length units.
    /// @param lj LJ cutoff in run length units.
    /// @param coul Site cutoff in run length units.
    /// @param g Ewald splitting in inverse run length.
    /// @param shift Subtract LJ energy at its cutoff.
    /// @param lj_weights LJ 1-2, 1-3, 1-4 fractions.
    /// @param coul_weights Coulomb 1-2, 1-3, 1-4 fractions.
    /// @param isolated Allow a single contribution for diagnostics.
    PairLJCutTip4pLong(int oxygen, int hydrogen, double d, double oh,
                       double angle, double epsilon, double sigma, double lj,
                       double coul, double g, bool shift = true,
                       std::array<double, 3> lj_weights = {1, 1, 1},
                       std::array<double, 3> coul_weights = {1, 1, 1},
                       bool isolated = false);
    const NeighborConsumer* as_neighbor_consumer() const override {
        return this;
    }
    /// @brief Required neighbor radius before adding skin.
    /// @return Maximum of LJ and extended Coulomb reach in run lengths.
    AccReal neighbor_cutoff() const override { return reach_; }
    std::optional<ATV::md::RespaTerm> respa_term() const override {
        return ATV::md::RespaTerm::pair;
    }
    const LongRangeParticipant* as_long_range_participant() const override {
        return this;
    }
    LongRangeContract long_range_contract() const override {
        return {LongRangeRole::RealSpace, g_,       std::sqrt(coul2_), 0,
                {oxygen_, hydrogen_, b_}, isolated_};
    }
    std::string name() const override { return "lj/cut/tip4p/long"; }
    bool requires_tag_index() const override { return true; }
    std::span<const GhostField> declare_ghosts() const override {
        static constexpr std::array fields = {
            GhostField::read_stable(kAtom_charge, "PairLJCutTip4pLong"),
            GhostField::read_stable(kAtom_type, "PairLJCutTip4pLong")};
        return fields;
    }
    /// @brief Last real-space LJ contribution.
    /// @return Energy in run units.
    double lj_energy() const { return lj_energy_; }
    /// @brief Last screened Coulomb contribution including special corrections.
    /// @return Energy in run units.
    double coul_energy() const { return coul_energy_; }
    void build(const BuildContext&) override;
    void launch(const LaunchContext&) override;

  private:
    friend class KSpacePPPM;
    AccReal reach_;
    double lj_energy_ = 0, coul_energy_ = 0;
    bool isolated_;
    int oxygen_, hydrogen_;
    double b_, epsilon_, sigma6_, lj2_, coul2_, g_, shift_;
    md::SpecialScaleTable lj_scale_, coul_scale_;
    internal::Tip4pSites sites_;
};
} // namespace ATV::cpu
