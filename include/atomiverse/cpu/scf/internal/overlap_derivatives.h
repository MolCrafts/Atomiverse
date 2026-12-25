// Private overlap response. Transplanted from libcint v6.2.0 src/g1e.c,
// src/autocode/grad1.c, src/cint1e.c, src/optimizer.c, src/cart2sph.c
// (Apache-2.0, Copyright (C) 2013- Qiming Sun <osirpt.sun@gmail.com>).
// Frozen-W response: PySCF 2.15.1 grad/rhf.py and grad/uhf.py (Apache-2.0).
#pragma once

#include "atomiverse/cpu/scf/native_integrals.h"
#include <cstddef>
#include <memory>
#include <vector>

namespace ATV::cpu::scf::internal {
// Method-owned, pre-scatter shell response; all arrays row-major.
// Build owns immutable shell identities, primitive data, transforms and bounded
// worker scratch. Geometry and W may change independently without rebuilding.
class OverlapDerivatives {
  public:
    OverlapDerivatives();
    ~OverlapDerivatives();
    OverlapDerivatives(const OverlapDerivatives&) = delete;
    OverlapDerivatives& operator=(const OverlapDerivatives&) = delete;
    void build(const std::vector<native::Atom>& atoms,
               const std::vector<native::Shell>& shells,
               const std::vector<int>& owners, int nout,
               const std::vector<double>& c2s,
               std::size_t budget = 256ull << 20);
    // xyz[natom,3], Bohr. All shell centers follow their explicit owner IDs.
    void refresh_geometry(const double* xyz);
    // W[nout,nout], Ha; optional beta is added, including aliased inputs.
    // Evaluates both center legs independently, every Cartesian/spherical
    // derivative block and -W:dS shell response, overwriting all outputs.
    void compute(const double* w, const double* beta = nullptr);
    void reset();
    // Canonical a>=b; layout [center(A,B),xyz,AO_A,AO_B], Bohr^-1.
    // Addresses are stable until successful rebuild. Failed builds preserve state.
    const double* block(int a, int b, bool spherical = false) const;
    const double* cartesian_blocks() const;
    const double* spherical_blocks() const;
    std::size_t cartesian_size() const;
    std::size_t spherical_size() const;
    // [shell_id,xyz], Ha/Bohr; no atom scatter or translation projection.
    const double* shell_pulay() const;
    int block_count() const;
    int pair_count() const;
    std::size_t workspace_bytes() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ATV::cpu::scf::internal
