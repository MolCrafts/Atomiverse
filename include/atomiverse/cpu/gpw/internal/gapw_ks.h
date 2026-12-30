/// @file Geometry-dependent matrices and grids for restricted all-electron GAPW.
#pragma once
#include "atomiverse/cpu/gpw/internal/gapw_projection.h"
#include "atomiverse/cpu/gpw/internal/multigrid.h"
#include <map>

namespace ATV::cpu::gpw::internal
{
struct GpwAoBasis;
class GapwKs
{
  public:
    GapwKs(const Frame& frame, double cutoff);
    [[nodiscard]] const auto& overlap_matrix() const { return overlap_; }
    [[nodiscard]] const auto& core() const { return core_; }
    [[nodiscard]] int electrons() const { return electrons_; }
    [[nodiscard]] double population() const { return population_; }
    double evaluate(const linalg::RealMatrix& density, linalg::RealMatrix& hamiltonian);

  private:
    void assemble(const Frame& frame, const std::vector<GpwAtom>& atoms, const GpwAoBasis& ao,
                  const std::map<int, GapwSpecies>& species, const std::vector<int>& offset);
    linalg::RealMatrix overlap_, core_;
    int electrons_ = 0;
    double population_ = 0;
    double nuclear = 0;
    MultiGrid grids;
    ProductSet products;
    CompactBasisGrid compensation;
    std::vector<GapwProjection> centers;
    std::vector<double> q, dual, total, energies, potential, rows, rho, smooth;
    std::array<std::vector<double>, 3> flux;
    double add_smooth_xc();
};
} // namespace ATV::cpu::gpw::internal
