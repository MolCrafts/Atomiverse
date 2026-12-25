/// @file cuda/potentials/periodic_torsion.cuh
/// @brief CUDA periodic 4-body styles on one table-driven kernel:
///        V = Σ_m K_m (1 + cos(n_m φ − δ_m)) over the dihedral or improper
///        list, the device twin of `cpu::md::PeriodicTorsionSet`.
///
/// | Style | Terms per type | Topology |
/// |---|---|---|
/// | `DihedralCharmm` (LAMMPS `dihedral_style charmm`) | one | dihedrals |
/// | `DihedralFourier` (LAMMPS `dihedral_style fourier`) | m | dihedrals |
/// | `ImproperCvff` (LAMMPS `improper_style cvff`) | one, δ ∈ {0, π} | impropers |
///
/// The term table, the multiple-angle sum and the geometry/force map are the
/// shared `core/periodic_torsion.h` and `core/dihedral_geom.h` (FP64).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "atomiverse/core/internal/charmm14.h"
#include "atomiverse/core/periodic_torsion.h"
#include "atomiverse/cuda/component/potential.cuh"

namespace ATV {
namespace cuda {
class DihedralCharmm;
class Backend;

/// @brief Device term table + the launch over one 4-body topology list.
class PeriodicTorsionSet {
  public:
    /// @brief Which topology list the set walks (owner = atom j).
    enum class Topology { Dihedral, Improper };

    /// @throws std::invalid_argument as `TorsionTable`.
    PeriodicTorsionSet(std::vector<std::vector<TorsionTerm>> terms,
                       Topology topology, const char* style);
    ~PeriodicTorsionSet();
    PeriodicTorsionSet(PeriodicTorsionSet&&) noexcept;
    PeriodicTorsionSet& operator=(PeriodicTorsionSet&&) noexcept;

    /// @brief Upload the table; check every tuple type has coefficients.
    void build(const BuildContext& ctx);
    /// @brief Forces, energy (dihedral or improper term) and virial.
    void compute(const LaunchContext& ctx);
    void destroy();

  private:
    friend class ATV::cuda::DihedralCharmm;
    friend class ATV::cuda::Backend;
    ATV::internal::Charmm14 endpoint_;
    TorsionTable table_;
    Topology topology_;
    const char* style_;
    struct State;
    std::unique_ptr<State> state_;
};

/// @brief LAMMPS `dihedral_style charmm`: V = K (1 + cos(nφ − δ)).
class DihedralCharmm : public Potential {
  public:
    /// @brief A bonded style reports under Bond.
    /// @return `ProfileCategory::bond`.
    ProfileCategory profile_category() const override {
        return ProfileCategory::bond;
    }
    /// @brief rRESPA: computes on the `dihedral` level (LAMMPS `level_dihedral`).
    std::optional<ATV::md::RespaTerm> respa_term() const override {
        return ATV::md::RespaTerm::dihedral;
    }
    /// @param K Force constants per type [eV]; @param n multiplicities
    ///        (≥ 1); @param delta phases [rad].
    DihedralCharmm(std::vector<double> K, std::vector<int> n,
                   std::vector<double> delta);
    /// @brief Add cutoff-free LJ and Coulomb energies to the pair tally.
    /// @param K Angular amplitudes [energy].
    /// @param n Multiplicities [dimensionless].
    /// @param delta Phases [rad].
    /// @param weights Endpoint fractions per dihedral type [0,1].
    /// @param lj14 Symmetric LJ rows [energy, length], without cutoffs.
    DihedralCharmm(std::vector<double> K, std::vector<int> n,
                   std::vector<double> delta, std::vector<double> weights,
                   std::vector<LJTypeCoeff> lj14);

    std::string name() const override { return "charmm_dihedral"; }
    Role role() const override { return 0; }
    bool graph_capturable() const override { return true; }
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override { set_.compute(ctx); }
    void destroy(const DestroyContext&) override { set_.destroy(); }

  private:
    friend class Backend;
    static void
    check_endpoints(const Frame& frame,
                    const std::vector<const ATV::internal::Charmm14*>& terms);
    PeriodicTorsionSet set_;
};

/// @brief LAMMPS `dihedral_style fourier`: Σ_m K_m (1 + cos(n_m φ − δ_m)).
class DihedralFourier : public Potential {
  public:
    /// @brief A bonded style reports under Bond.
    /// @return `ProfileCategory::bond`.
    ProfileCategory profile_category() const override {
        return ProfileCategory::bond;
    }
    /// @brief rRESPA: computes on the `dihedral` level (LAMMPS `level_dihedral`).
    std::optional<ATV::md::RespaTerm> respa_term() const override {
        return ATV::md::RespaTerm::dihedral;
    }
    explicit DihedralFourier(std::vector<std::vector<TorsionTerm>> terms);
    std::string name() const override { return "fourier_dihedral"; }
    Role role() const override { return 0; }
    bool graph_capturable() const override { return true; }
    void build(const BuildContext& ctx) override { set_.build(ctx); }
    void launch(const LaunchContext& ctx) override { set_.compute(ctx); }
    void destroy(const DestroyContext&) override { set_.destroy(); }

  private:
    PeriodicTorsionSet set_;
};

/// @brief LAMMPS `improper_style cvff`: V = K (1 + d cos(n φ)), d = ±1.
class ImproperCvff : public Potential {
  public:
    /// @brief A bonded style reports under Bond.
    /// @return `ProfileCategory::bond`.
    ProfileCategory profile_category() const override {
        return ProfileCategory::bond;
    }
    /// @brief rRESPA: computes on the `improper` level (LAMMPS `level_improper`).
    std::optional<ATV::md::RespaTerm> respa_term() const override {
        return ATV::md::RespaTerm::improper;
    }
    ImproperCvff(std::vector<double> K, std::vector<int> d, std::vector<int> n);
    std::string name() const override { return "cvff_improper"; }
    Role role() const override { return 0; }
    bool graph_capturable() const override { return true; }
    void build(const BuildContext& ctx) override { set_.build(ctx); }
    void launch(const LaunchContext& ctx) override { set_.compute(ctx); }
    void destroy(const DestroyContext&) override { set_.destroy(); }

  private:
    PeriodicTorsionSet set_;
};

} // namespace cuda
} // namespace ATV
