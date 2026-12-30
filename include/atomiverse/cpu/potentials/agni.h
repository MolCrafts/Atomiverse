/// @file cpu/potentials/agni.h
/// @brief Elemental AGNI force prediction from directional fingerprints.
#pragma once

#include <iosfwd>
#include <map>
#include <string>
#include <vector>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"

namespace ATV::cpu
{
/// @brief Add a fitted Cartesian force to each centre without a pair reaction, energy or virial.
class AGNI : public Potential, public NeighborConsumer
{
  public:
    /// @brief Load a generation 1 or 2 model for use in metal units.
    /// @param text LAMMPS agni file contents (angstrom, eV/angstrom).
    /// @param mapping One Frame atomic number and its label in the table.
    AGNI(const std::string& text, const std::map<int, std::string>& mapping);

    /// @brief Radius of the fingerprint environment.
    /// @return Required cutoff in angstrom, excluding skin.
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }
    [[nodiscard]] std::string name() const override { return "agni"; }
    [[nodiscard]] bool provides_energy() const override { return false; }
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }

    /// @brief Account for the fitted model and per-thread fingerprints in the Pair memory report.
    /// @return Allocated bytes, including padded training rows and spare vector capacity.
    [[nodiscard]] std::size_t memory_bytes() const override
    {
        return (eta_.capacity() + normalization_.capacity() + training_.capacity() + weights_.capacity() +
                scratch_.capacity()) *
               sizeof(double);
    }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

  private:
    std::size_t read_header(std::istream& input, const std::string& element);
    void read_training(std::istream& input, std::size_t count);
    template <bool Shifted>
    void evaluate(const LaunchContext& ctx);
    int species_{};
    int generation_{};
    double cutoff_{}, bias_{}, kernel_scale_{}, radial_denominator_{};
    std::vector<double> eta_, normalization_, training_, weights_, scratch_;
};
} // namespace ATV::cpu
