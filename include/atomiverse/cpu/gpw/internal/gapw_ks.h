/// @file Geometry-dependent matrices and grids for restricted all-electron GAPW.
#pragma once
#include "atomiverse/cpu/gpw/internal/gapw_projection.h"
#include "atomiverse/cpu/gpw/internal/multigrid.h"
#include <map>

namespace ATV::cpu::gpw::internal
{
struct GpwAoBasis;
struct GapwKs
{
    GapwKs(const Frame& frame, double cutoff);
    void assemble(const Frame& frame, const std::vector<GpwAtom>& atoms, const std::array<double, 3>& cell,
                  const GpwAoBasis& ao, const std::map<int, GapwSpecies>& species, const std::vector<int>& offset);
    double evaluate(const linalg::RealMatrix& density, linalg::RealMatrix& hamiltonian);
    linalg::RealMatrix overlap_matrix, core;
    int electrons = 0;
    double population = 0;
    double nuclear = 0;
    MultiGrid grids;
    ProductSet products;
    CompactBasisGrid compensation;
    std::vector<GapwProjection> centers;
};
} // namespace ATV::cpu::gpw::internal
