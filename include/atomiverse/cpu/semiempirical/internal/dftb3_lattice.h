#pragma once
#include <optional>

#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma_lattice.h"

namespace ATV::cpu::semiempirical::internal
{
// Geometry-dependent Γ sums, in Hartree and Bohr throughout.
class Dftb3Lattice
{
  public:
    struct Bond
    {
        int b;
        double x, y, z, r;
    };
    explicit Dftb3Lattice(int atoms, double real_cutoff = 24.);
    double refresh(const Box& box, const std::vector<int>& species, const std::vector<int>& offset,
                   const std::vector<double>& u, const std::vector<double>& du, std::vector<double>& x,
                   std::vector<double>& y, std::vector<double>& z, linalg::RealMatrix& h, linalg::RealMatrix& s,
                   Dftb3Scc& kernel, std::optional<double> exponent);
    void add_forces(const std::vector<double>& q, AccReal* fx, AccReal* fy, AccReal* fz);
    [[nodiscard]] const auto& bonds(int a) const { return rows[a]; }

  private:
    GammaLattice points;
    struct Gradient
    {
        double radial[3], cubic[3];
    };
    std::vector<Gradient> gradients;
    std::vector<std::vector<Bond>> rows;
    std::array<std::vector<double>, 3> field;
    std::vector<linalg::RealMatrix> blocks;
};
} // namespace ATV::cpu::semiempirical::internal
