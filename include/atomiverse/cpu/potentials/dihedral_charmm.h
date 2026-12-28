/// @file cpu/potentials/dihedral_charmm.h
/// @brief CHARMM periodic dihedral — V = K(1 + cos(nφ − δ)).
///
/// Angular energy goes to kEnergyDihedral. Positive endpoint weights
/// require ordinary 1–4 exclusions and contribute to kEnergyPair.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/cpu/potentials/dihedral.h"
#include "atomiverse/cpu/potentials/periodic_torsion.h"

namespace ATV::cpu
{

/// @brief Periodic Fourier torsion (CHARMM / AMBER-style).
///
/// Per type: V = K (1 + cos(n φ − δ)) with K [eV], n ≥ 1 (multiplicity),
/// δ [rad] (phase). The loop is the shared `md::PeriodicTorsionSet`
/// (also behind DihedralFourier and ImproperCvff).
class DihedralCharmm : public Dihedral
{
  public:
    /// @param K      Force constants per dihedral type [eV].
    /// @param n      Multiplicities per type (must be ≥ 1).
    /// @param delta  Phase shifts per type [radians].
    /// @throws std::invalid_argument on size mismatch, K finite check, or n < 1.
    DihedralCharmm(const std::vector<double>& K, const std::vector<int>& n, const std::vector<double>& delta);
    /// @brief Add cutoff-free LJ and Coulomb energies to the pair tally.
    /// @param K Angular amplitudes [energy].
    /// @param n Multiplicities [dimensionless].
    /// @param delta Phases [rad].
    /// @param weights Endpoint fractions per dihedral type [0,1].
    /// @param lj14 Symmetric LJ rows [energy, length], without cutoffs.
    DihedralCharmm(const std::vector<double>& K, const std::vector<int>& n, const std::vector<double>& delta,
                   std::vector<double> weights, const std::vector<LJTypeCoeff>& lj14);
    [[nodiscard]] bool requires_full_frame() const override { return !set_.endpoint_.weight.empty(); }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields = {GhostField::read_stable(kAtom_charge, "DihedralCharmm"),
                                              GhostField::read_stable(kAtom_type, "DihedralCharmm")};
        if (requires_full_frame())
            return fields;
        return {};
    }

    [[nodiscard]] std::string name() const override { return "charmm_dihedral"; }

    /// @brief Skip pair-virial from dihedrals when no barostat needs stress
    ///        (~extra 3 outer products per torsion). Default true.
    DihedralCharmm& set_compute_stress(bool on) &
    {
        set_.set_compute_stress(on);
        return *this;
    }
    DihedralCharmm set_compute_stress(bool on) &&
    {
        set_.set_compute_stress(on);
        return std::move(*this);
    }

    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    friend struct ATV::internal::Charmm14;
    static void check_endpoints(const Frame& frame, const std::vector<const ATV::internal::Charmm14*>& terms);
    md::PeriodicTorsionSet set_;
};

} // namespace ATV::cpu
