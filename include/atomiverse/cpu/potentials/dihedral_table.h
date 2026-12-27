#pragma once

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/dihedral.h"

namespace ATV::cpu {
/// @brief Periodic linear energy and torque tables indexed by dihedral type.
class DihedralTable final : public Dihedral {
    using Samples = std::vector<std::vector<double>>;

  public:
    /// @brief Resample each row onto a uniform grid over one turn.
    /// @param angles Strictly increasing knots [rad], span less than 2π.
    /// @param energies Energy samples [run energy units].
    /// @param torques Independent negative derivatives [energy/rad].
    /// An empty row requests centered differences on the uniform grid.
    /// @param points Number of grid points per turn (at least three).
    DihedralTable(Samples angles, const Samples& energies,
                  const Samples& torques, int points);
    /// @brief Identify the style in profiles.
    /// @return Component name.
    std::string name() const override { return "table_dihedral"; }
    /// @brief Reserve tuple and force storage.
    /// @param ctx Frame and runtime at setup.
    void build(const BuildContext& ctx) override;
    /// @brief Release resolved tuples.
    /// @param ctx Frame and runtime at teardown.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    struct Entry {
        double energy, torque, de, dt;
    };
    std::vector<Entry> grid_;
    std::size_t points_;
    double inv_step_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
