/// @file src/cpu/semiempirical/dftb2_hamiltonian.h
/// @brief Pair tables, lattice images, H0, overlap and repulsion of DFTB2 on the mio set.
#pragma once

#include <cmath>
#include <complex>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_mio_tables.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/mio_sk_table.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

using basis_data::DftbElementRow;
using Cplx = std::complex<double>;
using linalg::CplxMatrix;

/// Row of the mio element table.
/// @throws std::runtime_error for an element outside H/C/N/O/P/S.
const DftbElementRow& element_row(int z);

/// mio-1-1 pair cutoff [Å] (SK grid + distFudge).
inline double pair_rcut_A(const DftbElementRow& ea, const DftbElementRow& eb, int za, int zb)
{
    (void)ea;
    (void)eb;
    return internal::MioSkTable{za, zb}.cutoff();
}

struct LatVec
{
    double tx = 0, ty = 0, tz = 0;
    int n0 = 0, n1 = 0, n2 = 0; ///< integer lattice indices (for Bloch phase)
};

/// Lattice translations within reach of the pair tables; only T = 0 for a cluster.
std::vector<LatVec> lattice_images_for(const cpu::Box& box, const std::vector<const DftbElementRow*>& el,
                                       bool periodic);

/// Build the geometry-fixed SCC charge kernel γ for one launch.
///
/// γ depends on the geometry alone, so it is assembled **once** here rather
/// than re-derived per (a, b) inside the SCC loop — which is also what makes
/// the Ewald treatment of its 1/R half affordable.
internal::GammaLattice build_gamma(const std::vector<const DftbElementRow*>& el, const StorageReal* x,
                                   const StorageReal* y, const StorageReal* z, const cpu::Box& box, bool periodic,
                                   double ewald_cutoff, double ewald_accuracy);

/// Build H0/S at Γ with the same boundary as the SCC kernel.
void build_h0_s(int n_at, int n_ao, const std::vector<const DftbElementRow*>& el, const std::vector<int>& ao0,
                const int* type, const StorageReal* x, const StorageReal* y, const StorageReal* z, const cpu::Box& box,
                bool periodic, linalg::RealMatrix& H0, linalg::RealMatrix& S,
                const std::vector<std::vector<int>>& rows = {});

/// Pair repulsive energy [eV] over the same images as `build_h0_s`.
double repulsive_energy(int n_at, const int* type, const StorageReal* x, const StorageReal* y, const StorageReal* z,
                        const cpu::Box& box, const std::vector<const DftbElementRow*>& el, bool periodic,
                        const std::vector<std::vector<int>>& rows = {});

/// H = H0 + ½ (V_i + V_j) S with one potential per orbital [eV].
void apply_shift(const linalg::RealMatrix& H0, const linalg::RealMatrix& S, const std::vector<double>& potential,
                 linalg::RealMatrix& H);

/// exp(2πi κ·n) of the lattice translation n.
inline Cplx bloch_phase(const double kappa[3], int n0, int n1, int n2)
{
    constexpr double kTwoPi = 6.28318530717958647692;
    const double ang = kTwoPi * (kappa[0] * n0 + kappa[1] * n1 + kappa[2] * n2);
    return {std::cos(ang), std::sin(ang)};
}

} // namespace ATV::cpu::semiempirical::internal::dftb2
