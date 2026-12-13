/// @file cuda/planewave/internal/pw_forces.cuh
/// @brief Device analytic ionic forces for plane-wave DFT (local HF + KB).
///
/// After one CUDA SCF, F_I = F_I^loc + F_I^nl + F_I^Ewald. Local Hellmann–
/// Feynman and Kleinman–Bylander nonlocal terms run as device kernels;
/// Ewald is the shared host classical sum. See `cpu/planewave/internal/pw_forces`.
#pragma once

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/planewave/internal/device_density.cuh"
#include "atomiverse/cuda/planewave/internal/device_solver.cuh"
#include "atomiverse/cuda/planewave/pw_solver.cuh"
#include "atomiverse/electronic/smearing.h"
#include <array>
#include <vector>

namespace ATV {
namespace cuda {
namespace pw {
namespace internal {

struct ForceBreakdown {
    std::vector<std::array<double, 3>> without_kb_ha_bohr;
    std::vector<std::array<double, 3>> kb_ha_bohr;

    void evaluate(PW& method, const cpu::Frame& frame,
                  std::vector<std::array<double, 3>>& forces_ev_angstrom,
                  std::array<double, 6>& stress_ev_angstrom3) {
        method.standalone_(frame, &forces_ev_angstrom, &stress_ev_angstrom3, this);
    }
};

/// @brief Local Hellmann–Feynman forces on device: ρ(G) × v(G) × phase.
///
/// Kernel twin of CPU `accumulate_local_forces`. Accumulates into
/// `d_forces` [Hartree/Bohr] with atomicAdd. Caller zeros the buffer.
/// `d_vg` is [species][G]; `d_atom_species` maps atoms to its rows.
/// @param stream CUDA stream for the launch (pass `DeviceDensity::stream()`
///               so force kernels share the SCF stream).
void accumulate_local_forces_device(const cufftDoubleComplex* d_rho_G,
                                    const double* d_gx, const double* d_gy,
                                    const double* d_gz, const double* d_vg,
                                    const double* d_pos,
                                    const int* d_atom_species, int ng,
                                    int n_atoms, double omega, double* d_forces,
                                    cudaStream_t stream = nullptr);

/// @brief Analytic forces after a completed device SCF [eV/Å].
///
/// Local HF + KB nonlocal on device; Ewald on host. Re-solves bands at the
/// final V_eff for each k (CPU force-path twin). Restricted fixed-occ: one
/// V_eff and closed-shell f=2. Restricted metallic smear (`use_smear`): one
/// V_eff and per-band \(f_b\in[0,2]\) from a shared \(\mu\). Collinear spin
/// (`n_alpha ≥ 0`): local HF from total ρ; NL re-solves each spin channel
/// with f=1 and N_σ occupations. spin∧smear: shared μ over spin-orbitals,
/// \(f\in[0,1]\) via `smear_f_spinor`.
///
/// @param frame     Geometry [Å]; not mutated.
/// @param den       Device density after SCF mix (owns ρ(G)).
/// @param solver    Band solver bound to den grids, k-tables built.
/// @param ions          Ionic geometry and admitted radial data.
/// @param density_modes Reciprocal modes for the accepted density.
/// @param k_weights     Weights in the device solver's k-point order.
/// @param eigenvalues   Scratch output for band solves.
/// @param n_alpha   Occupied ↑ bands (−1 = restricted).
/// @param n_beta    Occupied ↓ bands (spin path only).
/// @param use_smear Restricted metallic-smear fractional NL path.
/// @param n_elec    Valence electron count (smear μ search; ignored if not smear).
/// @param accumulate_into Optional parent device Frame: add the resident force
///        directly after unit conversion, returning no host vector. Only the
///        existing classical host Ewald contribution is uploaded in this mode.
std::vector<std::array<double, 3>> pw_forces_analytic_impl(
    const cpu::Frame& frame, DeviceDensity& den, DeviceBandSolver& solver,
    const cpu::pw::internal::PWIons& ions,
    const cpu::pw::internal::GVectorList& density_modes,
    std::span<const AccReal> k_weights, xt::xarray<AccReal>& eigenvalues,
    int n_alpha = -1, int n_beta = -1, bool use_smear = false, int n_elec = 0,
    ATV::electronic::Smearing smear_kind =
        ATV::electronic::Smearing::fermi_dirac,
    double degauss_ha = 0.0, int mp_order = 1,
    cuda::Frame* accumulate_into = nullptr);

} // namespace internal
} // namespace pw
} // namespace cuda
} // namespace ATV
