/// @file Local dual basis and projected density of a single center.
#pragma once
#include "atomiverse/cpu/gpw/internal/gapw_local.h"
#include "atomiverse/cpu/gpw/internal/gpw_atom.h"

namespace ATV::cpu::gpw::internal
{
class GapwSpecies
{
  public:
    GapwSpecies(const GpwAtom& atom, double compensation);
    static double radius(int z);
    static double threshold(int z, int l, double eps);
    [[nodiscard]] const auto& orbital_radii() const { return radii; }
    [[nodiscard]] const auto& soft_basis() const { return soft; }

  private:
    friend class GapwProjection;
    GapwKind kind;
    std::shared_ptr<const GapwLocal> local;
    linalg::RealMatrix onsite, diffuse;
    std::vector<std::vector<double>> radii;
    std::vector<GridBasisFunction> projectors;
    std::vector<std::vector<double>> projector_radii;
    std::vector<GridBasisFunction> soft;

    void dualize(std::span<const int> offsets);
};

class GapwProjection
{
  public:
    GapwProjection(const GapwSpecies& species, int nb, int offset);
    void add_image(const GapwSpecies& species, const GridPrimitive& primitive, int column, double separation);
    void project(const linalg::RealMatrix& density, std::span<double> moments);
    void integrate(std::span<const double> dual, linalg::RealMatrix& fock);
    [[nodiscard]] const GapwCenter& center() const { return center_; }
    [[nodiscard]] double xc_energy() const { return exc; }

  private:
    std::shared_ptr<const GapwLocal> local;
    linalg::RealMatrix hard, soft;
    linalg::RealMatrix product, op;
    std::vector<double> h, s, vh, vs, scratch;
    GapwCenter center_;
    double exc = 0;
};
} // namespace ATV::cpu::gpw::internal
