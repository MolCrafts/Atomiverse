/// @file tests/cpu/gpw/internal/thread_width_helpers.h
/// @brief Shared set-up of the GPW grid-kernel thread-reproducibility tests
///        (test_collocate.cpp, test_xc_grid.cpp, test_multigrid.cpp,
///        test_kpoints.cpp).
///
/// The GPW grid kernels must return BITWISE-identical results at every
/// OpenMP thread count. This is a correctness gate, not a numerical-quality
/// one. Floating-point addition is not associative, so a reduction whose
/// split across threads is decided by the OpenMP runtime returns a different
/// sum on a different thread count — and, with a dynamic schedule, on a
/// different *run at the same* thread count. Those kernels feed the
/// Kohn-Sham matrix, so the SCF sees a slightly different Hamiltonian each
/// time. That is not harmless last-digit noise: the OT minimizer's Armijo
/// line search compares two total energies whose true difference falls below
/// the noise near convergence, so the comparison stops being a decision about
/// the physics. Measured on the ot-minimizer-water regression before this
/// gate existed, the same binary on the same input took 30, 31, 32, 34 or 45
/// SCF iterations at 8 threads, and one run in eight exhausted the
/// 200-iteration budget without converging at all.
///
/// Each test therefore asserts `==` on doubles deliberately: a tolerance here
/// would pass exactly the code this gate exists to reject.
///
/// The 1-thread result is the reference; 2/4/8/16 threads must reproduce it
/// exactly. Repeating at the widest count additionally catches a split that
/// depends on the *schedule* rather than the count.

#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

#include <omp.h>

#include "atomiverse/cpu/gpw/internal/collocate.h"

namespace atv_test::gpw
{

/// Thread counts every kernel must agree on, bitwise.
inline const std::vector<int> kWidths = {1, 2, 4, 8, 16};

/// Set the OpenMP width for the next kernel call. Every GPW build has OpenMP:
/// ATV_BUILD_GPW requires ATV_BUILD_HF, which requires OpenMP.
inline void set_width(int n) { omp_set_num_threads(n); }

/// Restores the width of the test process, also after a failed assertion.
class WidthRestorer
{
  public:
    WidthRestorer() = default;
    ~WidthRestorer() { set_width(saved_); }
    WidthRestorer(const WidthRestorer&) = delete;
    WidthRestorer& operator=(const WidthRestorer&) = delete;

  private:
    int saved_ = omp_get_max_threads();
};

/// A 4x4x4 lattice of narrow s-Gaussians in a 10 Bohr cube: 64 basis functions,
/// enough that a `schedule(dynamic, 8)` loop splits across threads, with tails
/// short enough that only a handful overlap at any grid point.
inline std::vector<ATV::cpu::gpw::GridBasisFunction> lattice_basis()
{
    std::vector<ATV::cpu::gpw::GridBasisFunction> basis;
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            for (int k = 0; k < 4; ++k)
            {
                ATV::cpu::gpw::GridPrimitive p;
                p.alpha = 4.0;
                p.coeff = 1.0;
                p.l[0] = p.l[1] = p.l[2] = 0;
                p.center[0] = 1.25 + 2.5 * i;
                p.center[1] = 1.25 + 2.5 * j;
                p.center[2] = 1.25 + 2.5 * k;
                basis.push_back(ATV::cpu::gpw::GridBasisFunction{p});
            }
        }
    }
    return basis;
}

/// An n^3 grid on the 10 Bohr cube of `lattice_basis()`.
inline ATV::cpu::gpw::UniformGrid cube_grid(int n)
{
    ATV::cpu::gpw::UniformGrid g;
    g.n[0] = g.n[1] = g.n[2] = n;
    g.L[0] = g.L[1] = g.L[2] = 10.0;
    g.origin[0] = g.origin[1] = g.origin[2] = 0.0;
    return g;
}

/// A reproducible, structure-free density matrix — no symmetry an accidental
/// cancellation could hide behind.
inline std::vector<double> pseudo_density(int nb)
{
    std::vector<double> P(static_cast<std::size_t>(nb) * nb);
    for (int u = 0; u < nb; ++u)
    {
        for (int v = 0; v < nb; ++v)
            P[static_cast<std::size_t>(u) * nb + v] = std::sin(0.7 * u + 1.3 * v) / (1.0 + 0.1 * (u + v));
    }
    return P;
}

/// A reproducible grid potential/density field.
inline std::vector<double> pseudo_field(const ATV::cpu::gpw::UniformGrid& g)
{
    const long ng = g.npts();
    std::vector<double> v(static_cast<std::size_t>(ng));
    for (long i = 0; i < ng; ++i)
    {
        v[static_cast<std::size_t>(i)] =
            0.05 * std::sin(0.013 * static_cast<double>(i)) + 0.02 * std::cos(0.0031 * static_cast<double>(i));
    }
    return v;
}

} // namespace atv_test::gpw
