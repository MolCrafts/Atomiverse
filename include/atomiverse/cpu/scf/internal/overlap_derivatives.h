// Private overlap response, contracted with a frozen energy-weighted density.
#pragma once

#include "atomiverse/cpu/scf/native_integrals.h"
#include <cstddef>
#include <memory>
#include <vector>

namespace ATV::cpu::scf::internal
{
// Method-owned, pre-scatter shell response; all arrays row-major.
// Build owns immutable shell identities, primitive data, transforms and bounded
// worker scratch. Geometry and W may change independently without rebuilding.
class OverlapDerivatives
{
  public:
    OverlapDerivatives();
    ~OverlapDerivatives();
    OverlapDerivatives(const OverlapDerivatives&) = delete;
    OverlapDerivatives& operator=(const OverlapDerivatives&) = delete;
    void build(const std::vector<native::Atom>& atoms, const std::vector<native::Shell>& shells,
               const std::vector<int>& owners, int nout, const std::vector<double>& c2s,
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
    [[nodiscard]] const double* block(int a, int b, bool spherical = false) const;
    [[nodiscard]] const double* cartesian_blocks() const;
    [[nodiscard]] const double* spherical_blocks() const;
    [[nodiscard]] std::size_t cartesian_size() const;
    [[nodiscard]] std::size_t spherical_size() const;
    // [shell_id,xyz], Ha/Bohr; no atom scatter or translation projection.
    [[nodiscard]] const double* shell_pulay() const;
    [[nodiscard]] int block_count() const;
    [[nodiscard]] int pair_count() const;
    [[nodiscard]] std::size_t workspace_bytes() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ATV::cpu::scf::internal
