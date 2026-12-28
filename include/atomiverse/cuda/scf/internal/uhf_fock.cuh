/// @file cuda/scf/internal/uhf_fock.cuh
/// @brief internal::UHFFockDevice — device 1e/ERI and unrestricted Fock.
///
/// F^σ = Hcore + J[Pα+Pβ] − K[P^σ]. Integrals are `launch_1e_integrals_sp` /
/// `launch_eri_sp` (l ≤ 1). No host ERI. Owned by `UhfScfCycle` only.
#pragma once
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/scf/internal/eri_pair_order.cuh"

#include "atomiverse/cuda/scf/internal/rhf_fock.cuh"
#include "atomiverse/cuda/scf/internal/solver_context.cuh"
#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"
#include "atomiverse/cuda/scf/scf_workspace.cuh"

namespace ATV {
namespace cuda {
namespace scf {
namespace internal {

#ifdef ATV_HAS_HF

/// @brief Device s/p UHF Fock (setup uploads shells; step contracts ERI).
class UHFFockDevice {
  public:
    /// @param n_shells Molecular contracted shells.
    /// @param n_ao Cartesian AO count.
    /// @param n_prim Primitives per shell (STO-3G = 3).
    /// @param alpha_mol Unnormalized exponents [n_shells * n_prim].
    /// @param coeff_mol Unnormalized coefficients [n_shells * n_prim].
    /// @param L_mol Angular momentum per shell (0 or 1).
    /// @param atom_of_mol Atom index of each shell.
    /// @param n_alpha Alpha electrons.
    /// @param n_beta Beta electrons.
    UHFFockDevice(int n_shells, int n_ao, int n_prim, const double* alpha_mol,
                  const double* coeff_mol, const int* L_mol,
                  const int* atom_of_mol, int n_alpha, int n_beta);

    /// Allocate both spins and upload the shell data, for every geometry.
    void build(const SolverContext& ctx, SCFWorkspace& ws, UhfBeta& beta);
    /// @copydoc RHFFockDevice::refresh
    void refresh(const SolverContext& ctx, const Box& box, SCFWorkspace& ws,
                 EriPairOrder& order, const double* positions_bohr,
                 int* first_error);
    void step(const SolverContext& ctx, SCFWorkspace& ws, UhfBeta& beta);
    void destroy(SCFWorkspace& ws);

  private:
    RHFFockDevice integrals_; ///< Shell data, integrals and orthogonalizer.
    int n_ao_ = 0;
    int n_alpha_ = 0;
    int n_beta_ = 0;
    void* cublas_handle_ = nullptr;
    double* d_temp_ = nullptr;
};

#endif

} // namespace internal
} // namespace scf
} // namespace cuda
} // namespace ATV
