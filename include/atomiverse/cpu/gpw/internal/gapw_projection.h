/// @file Local dual basis and projected density of a single center.
#pragma once
#include "atomiverse/cpu/gpw/internal/gapw_local.h"
#include "atomiverse/cpu/gpw/internal/gpw_atom.h"

namespace ATV::cpu::gpw::internal
{
struct GapwSpecies
{
    GapwSpecies(const GpwAtom& atom, double compensation);
    GapwKind kind;
    std::shared_ptr<const GapwLocal> local;
    linalg::RealMatrix onsite, diffuse;
    std::vector<std::vector<double>> radii;
    std::vector<GridBasisFunction> projectors;
    std::vector<std::vector<double>> projector_radii;
    std::vector<GridBasisFunction> soft;

    void dualize(std::span<const int> offsets);
    static double radius(int z);
    static double threshold(int z, int l, double eps);
};

struct GapwProjection
{
    std::shared_ptr<const GapwLocal> local;
    linalg::RealMatrix hard, soft;
    std::vector<double> h, s, vh, vs, scratch;
    GapwCenter center;
    double exc = 0;

    GapwProjection(const GapwSpecies& species, int nb, int offset);
    void project(const linalg::RealMatrix& density, std::span<double> moments);
    void integrate(std::span<const double> dual, linalg::RealMatrix& fock);
};
} // namespace ATV::cpu::gpw::internal
