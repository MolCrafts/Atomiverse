/// @brief Fixed MP2 pair natural orbitals for spatial CCSD doubles.
#pragma once

#include <cstddef>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal
{
class CcPairDomains
{
  public:
    using Doubles = xt::xtensor<double, 4>;

    /// Build one domain per unordered occupied pair from M(i,j,a,b).
    CcPairDomains(const Doubles& mp2, double threshold);
    [[nodiscard]] const std::vector<int>& ranks() const { return ranks_; }

    /// Replace each block X by P X P, and complete the reverse pair by transposition.
    void project(Doubles& x);

    /// Convert Jacobi proposals to allowed updates and return max |P R2 P| [Ha].
    double update(const Doubles& current, const Doubles& denominator, Doubles& proposal);

  private:
    struct Pair
    {
        std::size_t i, j, offset;
        int rank;
    };
    int nv_;
    int workers_ = 1;
    std::vector<int> ranks_;
    std::vector<Pair> pairs_;
    std::vector<double> orbitals_;
    std::vector<double> scratch_;
};
} // namespace ATV::cpu::scf::internal
