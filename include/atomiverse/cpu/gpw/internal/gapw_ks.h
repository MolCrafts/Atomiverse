/// @file Geometry-dependent matrices and grids for restricted all-electron GAPW.
#pragma once
#include "atomiverse/cpu/gpw/internal/gapw_projection.h"
#include "atomiverse/cpu/gpw/internal/multigrid.h"

namespace ATV::cpu::gpw::internal
{
struct GapwKs
{
    GapwKs(const Frame& frame, double cutoff);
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
