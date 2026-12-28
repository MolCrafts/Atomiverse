#pragma once
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/special_scale.h"
#include <array>
#include <complex>

namespace ATV::cpu
{
namespace md
{
struct PairTotals;
}
/// @brief Complete conducting Coulomb interaction for fixed neutral periodic
/// orthorhombic cells on one rank. Do not add another Coulomb term.
class PeriodicFMM final : public Potential
{
  public:
    /// @brief Select the harmonic truncation and explicit image region.
    /// @param order Maximum total harmonic degree (8 through 36).
    /// @param shells Number of explicit image layers per axis (2 through 6).
    /// @param special Dimensionless 1-2, 1-3 and 1-4 Coulomb scales.
    /// @param leaf_capacity Target maximum mean particles per leaf.
    explicit PeriodicFMM(int order = 32, int shells = 4, std::array<double, 3> special = {1, 1, 1},
                         int leaf_capacity = 96);
    /// @brief Identify this interaction.
    /// @return Component name.
    std::string name() const override { return "periodic/fmm"; }
    /// @brief Cache the lattice translation and its cell derivatives.
    /// @param ctx Driver build context.
    void build(const BuildContext& ctx) override;
    /// @brief Accumulate potential energy, forces and extensive virial.
    /// @param ctx Driver launch context.
    void launch(const LaunchContext& ctx) override;

  private:
    using Complex = std::complex<double>;
    int p_, shells_, capacity_, count_ = 0, grid_ = 1;
    std::vector<int> bin_, start_, rows_;
    std::vector<std::array<double, 3>> offsets_;
    std::vector<double> charges_, x_, y_, z_;
    std::vector<Complex> roots_;
    void transform(Complex* data, int width, bool inverse) const;
    std::array<double, 3> box_{};
    void build_special_pairs_(const Frame& f);
    /// Lattice sum of the cell pair `shift`: value and six strain derivatives
    /// of every harmonic. `basis` is scratch of one expansion.
    void add_lattice_sum_(const std::array<int, 3>& shift, Complex* basis, Complex* kernel) const;
    void add_lattice_point_(const std::array<int, 3>& image, bool reciprocal, const std::array<int, 3>& shift,
                            Complex* basis, Complex* kernel) const;
    /// Sort the charges into cells; leave their offsets from the cell centres
    /// and the sum of charge times offset in `dipole`.
    void bin_charges_(const StorageReal* q, const std::array<const StorageReal*, 3>& xyz,
                      const std::array<double, 3>& side, std::array<double, 3>& dipole);
    /// Multipole moments of every cell.
    void sum_moments_();
    /// Local expansions from the transformed moments, with their energy and virial.
    void translate_to_local_(double ke, bool with_stress, double& energy, double (&w)[6]);
    /// Forces of the local expansions and of the surface dipole term `c`.
    void set_far_forces_(const StorageReal* q, double ke, double c, const std::array<double, 3>& dipole,
                         double (&w)[6]);
    /// Fail when the tags or the exclusions changed since the build.
    void check_special_pairs_(const Frame& f);
    /// Bring the bonded pairs from full strength to their special weights.
    void add_special_pairs_(const StorageReal* q, const std::array<const StorageReal*, 3>& xyz, double ke,
                            double length, const std::array<double, 3>& side, md::PairTotals& totals);
    /// Direct sum over the near cells.
    void add_near_field_(const StorageReal* q, double ke, const std::array<double, 3>& side, double& energy,
                         double (&w)[6]);

    md::SpecialScaleTable special_;
    std::vector<TagInt> tags_;
    std::vector<Complex> lattice_;
    std::vector<Complex> moments_, local_, basis_;
    std::vector<std::array<double, 3>> forces_;
};
} // namespace ATV::cpu
