#pragma once

#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "gfn1_geometry.h"
#include "gfn2_lattice.h"

namespace ATV::cpu::semiempirical::internal
{
// Gamma sums in atomic units. The two generations use the same image and
// Ewald grids, but differ in shell hardness averaging and dispersion.
class Gfn1Lattice
{
  public:
    Gfn1Lattice(const Box& box, const Gfn1System& sys, double angstrom);
    [[nodiscard]] const Strain& strain() const { return strain_; }
    void prepare(const Box& box) { grid_.prepare(box); }
    double geometry(const LaunchContext& ctx, Gfn1System& sys, gpw::D3MolecularWorkspace& d3, std::vector<Triple>& grad,
                    bool derivatives);
    void gradient(Gfn1System& sys, const linalg::RealMatrix& p, const linalg::RealMatrix& w, std::span<const double> v,
                  std::span<const double> q, std::vector<Triple>& grad);

  private:
    Gfn2Lattice grid_;
    double bohr_;
    std::vector<double> exponent_;
    std::vector<Triple> dgamma_;
    std::vector<Strain> gamma_strain_;
    Strain strain_{};
    bool stress_ = false;
    std::vector<int> seen_, sites_;
    std::span<const int> sites(int a);
    void electrostatics(Gfn1System& sys, bool derivatives);
    void charge_gradient(const Gfn1System& sys, std::span<const double> q, std::vector<Triple>& grad);
    void ewald_block(Gfn1System& sys, int a, int b, std::span<Triple> dg);
    double dispersion(Gfn1System& sys, gpw::D3MolecularWorkspace& d3, std::vector<Triple>& grad);
};
} // namespace ATV::cpu::semiempirical::internal
