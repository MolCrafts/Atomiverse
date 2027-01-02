/// @file cuda/potentials/periodic_torsion.cuh
/// @brief CUDA periodic 4-body styles on one table-driven kernel:
///        V = Σ_m K_m (1 + cos(n_m φ − δ_m)) over the dihedral or improper
///        list, the device twin of `cpu::md::PeriodicTorsionSet`.
///
/// | Style | Terms per type | Topology |
/// |---|---|---|
/// | `DihedralCharmm` | one | dihedrals |
/// | `DihedralFourier` | m | dihedrals |
/// | `ImproperCvff` | one, δ ∈ {0, π} | impropers |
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

namespace ATV::cuda
{
class DihedralCharmm;

/// @brief Device term table + the launch over one 4-body topology list.
class PeriodicTorsionSet
{
  public:
    /// @brief Which topology list the set walks (owner = atom j).
    enum class Topology
    {
        Dihedral,
        Improper
    };

    /// @throws std::invalid_argument as `TorsionTable`.
    PeriodicTorsionSet(const std::vector<std::vector<TorsionTerm>>& terms, Topology topology, const char* style);
    ~PeriodicTorsionSet();
    PeriodicTorsionSet(const PeriodicTorsionSet&) = delete;
    PeriodicTorsionSet& operator=(const PeriodicTorsionSet&) = delete;
    PeriodicTorsionSet(PeriodicTorsionSet&&) noexcept;
    PeriodicTorsionSet& operator=(PeriodicTorsionSet&&) noexcept;

    /// @brief Upload the table; check every tuple type has coefficients.
    void build(const BuildContext& ctx);
    /// @brief Forces, energy (dihedral or improper term) and virial.
    void compute(const LaunchContext& ctx);
    void destroy();

  private:
    friend DihedralCharmm;
    friend struct ATV::internal::Charmm14;
    ATV::internal::Charmm14 endpoint_;
    TorsionTable table_;
    Topology topology_;
    const char* style_;
    struct State;
    std::unique_ptr<State> state_;
};

/// @brief CHARMM dihedral: V = K (1 + cos(nφ − δ)).
class DihedralCharmm : public Potential
{
  public:
    /// @brief A bonded style reports under Bond.
    /// @return `ProfileCategory::bond`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::bond; }
    /// @brief rRESPA: computes on the `dihedral` level.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::dihedral; }
    /// @param K Force constants per type [eV]; @param n multiplicities
    ///        (≥ 1); @param delta phases [rad].
    DihedralCharmm(const std::vector<double>& K, const std::vector<int>& n, const std::vector<double>& delta);
    /// @brief Add cutoff-free LJ and Coulomb energies to the pair tally.
    /// @param K Angular amplitudes [energy].
    /// @param n Multiplicities [dimensionless].
    /// @param delta Phases [rad].
    /// @param weights Endpoint fractions per dihedral type [0,1].
    /// @param lj14 Symmetric LJ rows [energy, length], without cutoffs.
    DihedralCharmm(const std::vector<double>& K, const std::vector<int>& n, const std::vector<double>& delta,
                   std::vector<double> weights, const std::vector<LJTypeCoeff>& lj14);

    [[nodiscard]] std::string name() const override { return "charmm_dihedral"; }
    [[nodiscard]] Role role() const override { return 0; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override { set_.compute(ctx); }
    void destroy(const DestroyContext& /*ctx*/) override { set_.destroy(); }

  private:
    friend struct ATV::internal::Charmm14;
    static void check_endpoints(const Frame& frame, const std::vector<const ATV::internal::Charmm14*>& terms);
    PeriodicTorsionSet set_;
};

/// @brief Fourier dihedral: Σ_m K_m (1 + cos(n_m φ − δ_m)).
class DihedralFourier : public Potential
{
  public:
    /// @brief A bonded style reports under Bond.
    /// @return `ProfileCategory::bond`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::bond; }
    /// @brief rRESPA: computes on the `dihedral` level.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::dihedral; }
    explicit DihedralFourier(const std::vector<std::vector<TorsionTerm>>& terms);
    [[nodiscard]] std::string name() const override { return "fourier_dihedral"; }
    [[nodiscard]] Role role() const override { return 0; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] ForceAccess force_access() const override
    {
        return typeid(*this) == typeid(DihedralFourier) ? ForceAccess::force : ForceAccess::barrier;
    }
    void build(const BuildContext& ctx) override { set_.build(ctx); }
    void launch(const LaunchContext& ctx) override { set_.compute(ctx); }
    void destroy(const DestroyContext& /*ctx*/) override { set_.destroy(); }

  private:
    PeriodicTorsionSet set_;
};

/// @brief CVFF improper: V = K (1 + d cos(n φ)), d = ±1.
class ImproperCvff : public Potential
{
  public:
    /// @brief A bonded style reports under Bond.
    /// @return `ProfileCategory::bond`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::bond; }
    /// @brief rRESPA: computes on the `improper` level.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::improper; }
    ImproperCvff(const std::vector<double>& K, const std::vector<int>& d, const std::vector<int>& n);
    [[nodiscard]] std::string name() const override { return "cvff_improper"; }
    [[nodiscard]] Role role() const override { return 0; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    void build(const BuildContext& ctx) override { set_.build(ctx); }
    void launch(const LaunchContext& ctx) override { set_.compute(ctx); }
    void destroy(const DestroyContext& /*ctx*/) override { set_.destroy(); }

  private:
    PeriodicTorsionSet set_;
};

} // namespace ATV::cuda
