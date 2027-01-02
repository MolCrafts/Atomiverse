#pragma once
#include <optional>

#include "atomiverse/cpu/semiempirical/internal/dftb3_damped_gamma.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma_lattice.h"

namespace ATV::cpu::semiempirical::internal
{
class Dftb3KMesh;
// Geometry-dependent Γ sums, in Hartree and Bohr throughout.
class Dftb3Lattice
{
  public:
    struct Bond
    {
        int b{};
        double x{}, y{}, z{}, r{};
        std::array<int, 3> translation{};
    };
    static constexpr double ewald_cutoff = 24.;
    explicit Dftb3Lattice(int atoms, double real_cutoff = ewald_cutoff);
    void prepare_cell(const Box& box, double max_bond);
    double refresh(const Box& box, const std::vector<int>& species, const std::vector<int>& offset,
                   const std::vector<double>& u, const std::vector<double>& du, std::vector<double>& x,
                   std::vector<double>& y, std::vector<double>& z, linalg::RealMatrix& h, linalg::RealMatrix& s,
                   Dftb3Scc& kernel, std::optional<double> exponent, const DftbImages* list = nullptr,
                   Dftb3KMesh* mesh = nullptr, bool diagonal = false);
    void add_forces(const std::vector<double>& q, AccReal* fx, AccReal* fy, AccReal* fz,
                    const DftbImages* list = nullptr);
    // Fixed-charge strain derivative [Ha], with paired off-diagonal strains.
    void add_strain(const std::vector<double>& q, const std::vector<int>& species, const std::vector<double>& u,
                    const std::vector<double>& du, const DftbImages& images, double* strain) const;
    [[nodiscard]] const auto& bonds(int a) const { return rows[a]; }

  private:
    GammaLattice points;
    GammaScreening screening[17][17]{};
    bool diagonal_order = false;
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
