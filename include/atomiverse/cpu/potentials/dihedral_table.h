#pragma once
#include <optional>
#include <vector>

#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"

namespace ATV::cpu
{
/// @brief Periodic linear or cubic energy and torque tables indexed by dihedral type.
class DihedralTable : public Potential
{
  protected:
    using Samples = std::vector<std::vector<double>>;
    [[nodiscard]] bool uses_spline() const { return !cubic_.empty(); }
    template <bool Spline, typename Tapers = std::nullptr_t>
    void accumulate(const LaunchContext& ctx, Tapers tapers = nullptr);

  public:
    /// @brief Resample each row onto a uniform grid over one turn.
    /// @param angles Strictly increasing knots [rad], span less than 2π.
    /// @param energies Energy samples [run energy units].
    /// @param torques Independent negative derivatives [energy/rad].
    /// For an empty row, linear mode uses centered differences on the uniform grid.
    /// Spline mode uses the negative derivative of the periodic energy spline.
    /// @param points Number of grid points per turn (at least three).
    /// @param spline Use periodic cubic splines, deriving missing torque from energy.
    DihedralTable(Samples angles, const Samples& energies, const Samples& torques, int points, bool spline = false);
    /// @brief Identify the style in profiles.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "table_dihedral"; }
    /// @brief Account for torsions with the bonded interactions.
    /// @return Bond profiling category.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::bond; }
    /// @brief Schedule this potential at the dihedral rRESPA level.
    /// @return Dihedral term.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::dihedral; }
    /// @brief The table depends only on geometry for fixed coefficients.
    /// @return True for trial evaluations.
    [[nodiscard]] bool trial_invariant() const override { return true; }
    /// @brief Reserve tuple and force storage.
    /// @param ctx Frame and runtime at setup.
    void build(const BuildContext& ctx) override;
    /// @brief Accumulate energy, requested forces and virial.
    /// @param ctx Driver evaluation context.
    void launch(const LaunchContext& ctx) override;
    /// @brief Release resolved tuples.
    /// @param ctx Frame and runtime at teardown.
    void destroy(const DestroyContext& ctx) override;

  private:
    struct Entry
    {
        double energy, torque, de, dt;
    };
    std::vector<Entry> grid_;
    struct alignas(64) Cubic
    {
        Entry entry;
        double e2, e3, t2, t3;
    };
    std::vector<Cubic> cubic_;
    /// Interpolate the samples of one type at the grid points.
    void sample_grid_(const std::vector<double>& x, const std::vector<double>& e, const std::vector<double>& f,
                      bool spline, std::vector<Entry>& row) const;
    /// Append one type; without tabulated `torques` they are the slopes of the energy.
    void append_linear_(std::vector<Entry>& row, bool torques);
    void append_cubic_(std::vector<Entry>& row, bool torques);
    std::size_t points_;
    double inv_step_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
