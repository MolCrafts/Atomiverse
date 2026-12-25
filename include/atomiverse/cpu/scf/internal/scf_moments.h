/// @file cpu/scf/internal/scf_moments.h
/// @brief Private zero-origin molecular moments; atomic units internally.
/// Algorithm transplanted from libcint v6.2.0 src/g1e.c, src/g1e.h and
/// src/autocode/intor1.c (Apache-2.0, Copyright 2013 Qiming Sun), and PySCF
/// 2.15.1 scf/hf.py dip_moment/quad_moment (Apache-2.0). No traceless transform.
#pragma once

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/native_integrals.h"
#include <array>
#include <vector>

namespace ATV::cpu::scf::internal {

// Contracted Cartesian shell block, component-major: S,x,y,z,xx,xy,xz,yy,yz,zz.
// Output has 10*A.n_cart*B.n_cart entries and is overwritten. Orbital l<=f;
// rr needs the ket recurrence through l+2. Normalization is in shell.coeff.
void moment_block(const native::ShellBlock& A, const native::ShellBlock& B,
                  double* out);

// Physical values only; no operator matrices are retained. P is already the
// total accepted density (RKS factor two, UKS alpha+beta). c2s is the existing
// engine dual: Pcart = c2s * P * c2s^T; empty means Cartesian.
class ScfMoments {
  public:
    ScfMoments(const std::vector<native::Atom>& atoms,
               const std::vector<native::Shell>& shells, const RealMatrix& P,
               const xt::xtensor<double, 2>& c2s);
    std::array<double, 3> dipole{};         // e Bohr; origin (0,0,0)
    std::array<double, 9> quadrupole_raw{}; // e Bohr^2; row-major
    void publish(Frame& frame) const;       // overwrite, public e Angstrom(^2)
};
} // namespace ATV::cpu::scf::internal
