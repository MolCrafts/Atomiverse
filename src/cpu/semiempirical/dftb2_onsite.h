/// @file src/cpu/semiempirical/dftb2_onsite.h
/// @brief Molecular mio on-site populations and their variational potential.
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
    void prepare(std::span<const int> species, std::span<const DftbOnsiteIntegral> rows,
                 const std::map<int, std::pair<std::string, double>>& blocks = {}, bool shell_scc = false,
                 bool polarized = false, bool shell_spin = false);
    [[nodiscard]] std::size_t packed_size() const { return input_.size(); }
    void seed(std::span<const double> dq);
    double populations(const linalg::RealMatrix& density, const linalg::RealMatrix& overlap, std::span<const int> ao0,
                       const linalg::RealMatrix* beta = nullptr);
    void update(std::span<double> dq, ChargeMixer* mixer);
    [[nodiscard]] double energy() const;
    void shell_populations(std::vector<double>& populations) const;
    // Add scale * (TX + XT), for X = S in the Hamiltonian or P in the Pulay term.
    void add_shift(const linalg::RealMatrix& x, std::span<const int> ao0, double scale, linalg::RealMatrix& target,
                   bool beta = false) const;

  private:
    struct Block
    {
        std::size_t start = 0;
        int orbitals = 0;
        double valence = 0.;
        double ss = 0., sp = 0., pp = 0.;
        std::array<double, 16> t{};
    };
    static void fll_shift(Block& block, const double* population);
    bool fll_ = false;
    bool shell_scc_ = false;
    bool shell_spin_ = false;
    std::vector<Block> blocks_, spin_blocks_;
    // Packed upper triangle, column by column. Only H has a single entry.
    std::vector<double> input_, output_;
};
} // namespace ATV::cpu::semiempirical::internal::dftb2
