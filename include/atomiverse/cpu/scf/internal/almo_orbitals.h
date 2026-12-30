/// @file cpu/scf/internal/almo_orbitals.h
/// @brief Nonorthogonal occupied union and fragment-restricted variations.
#pragma once

#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/scf/dense_matrix.h"

namespace ATV::cpu::scf::internal
{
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
