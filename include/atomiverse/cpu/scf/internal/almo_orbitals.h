/// @file cpu/scf/internal/almo_orbitals.h
/// @brief Nonorthogonal occupied union and fragment-restricted variations.
#pragma once

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/scf/dense_matrix.h"

#include <array>
#include <vector>

namespace ATV::cpu::scf::internal
{
struct IntegralView;

struct AlmoMonomer
{
    RealMatrix occupied, x, core;
    double energy, nuclear;
};

/// Isolated orbitals and densities embedded in the dimer AO basis.
struct AlmoProduct
{
    RealMatrix occupied;
    std::array<RealMatrix, 2> local, density;
    std::array<std::vector<int>, 2> rows;
};

AlmoProduct almo_product(const Frame& frame, const IntegralView& ints, const std::array<AlmoMonomer, 2>& fragments);

/// Classical interaction with the partner Coulomb matrix from the frozen J/K pass.
double almo_electrostatic(const IntegralView& ints, const std::array<AlmoMonomer, 2>& fragments,
                          const AlmoProduct& product, const RealMatrix& jb);

/// Workspace for the dual orbitals D = C (C^T S C)^-1 and their density.
class AlmoProjector
{
  public:
    AlmoProjector(std::size_t n, std::size_t occupied);
    const RealMatrix& density(const RealMatrix& c, const RealMatrix& s);
    const RealMatrix& gradient(const RealMatrix& f);

  private:
    RealMatrix sc_, dual_, gram_, density_, gradient_;
};

/// The columns of local span one fragment and are S-orthonormal.
/// The other occupied block is held fixed for one projected diagonalization.
class AlmoBlock
{
  public:
    AlmoBlock(RealMatrix local, int start, int count);
    void update(const RealMatrix& c, const RealMatrix& s, const RealMatrix& f, RealMatrix& next);
    void restrict_gradient(const RealMatrix& gradient, double* out) const;

  private:
    RealMatrix local_;
    int start_, count_;
    linalg::GeneralizedEigenSolver solver_;
    RealMatrix w_, work_, metric_, h_, coefficients_;
};
} // namespace ATV::cpu::scf::internal
