/// @file src/cpu/semiempirical/dftb2_onsite.h
/// @brief Restricted mio on-site populations and their variational potential.
#pragma once

#include <array>
#include <span>
#include <vector>

#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{
class OnsiteBlocks
{
  public:
    void prepare(std::span<const int> species, std::span<const DftbOnsiteIntegral> rows);
    [[nodiscard]] std::size_t packed_size() const { return input_.size(); }
    void seed(std::span<const double> dq);
    double populations(const linalg::RealMatrix& density, const linalg::RealMatrix& overlap, std::span<const int> ao0);
    void update(std::span<double> dq, ChargeMixer* mixer);
    [[nodiscard]] double energy() const;
    // Add scale * (TX + XT), for X = S in the Hamiltonian or P in the Pulay term.
    void add_shift(const linalg::RealMatrix& x, std::span<const int> ao0, double scale,
                   linalg::RealMatrix& target) const;

  private:
    struct Block
    {
        std::size_t start;
        double valence, sp, pp;
        std::array<double, 16> t;
    };
    std::vector<Block> blocks_;
    // Packed upper triangle, column by column. Only H has a single entry.
    std::vector<double> input_, output_;
};
} // namespace ATV::cpu::semiempirical::internal::dftb2
