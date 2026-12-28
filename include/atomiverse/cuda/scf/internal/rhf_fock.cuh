/// @file cuda/scf/internal/rhf_fock.cuh
/// @brief internal::RHFFockDevice — F = Hcore + G(P), F' = Xᵀ F X.
///
/// Owned by `the concrete method (cuda::scf::RHF) private cycle` only.
#pragma once
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/scf/internal/eri_pair_order.cuh"

#include <vector>

#include "atomiverse/cuda/linalg/eigen_solver.cuh"
#include "atomiverse/cuda/scf/internal/solver_context.cuh"
#include "atomiverse/cuda/scf/scf_workspace.cuh"

namespace ATV {
namespace cuda {
namespace scf {
namespace internal {
class PolarResponse;

#ifdef ATV_HAS_HF

/// @brief Fock build with uniform s/p or ragged device integral kernels.
///
/// Molecular shell list (mixed Z OK). Host provides per-shell α/c/L
/// and atom ownership; geometry centers expand on device from atom positions.
/// AO count is `n_ao` (s→1, p→3 cart AOs per shell), not n_shells.
class RHFFockDevice {
  public:
    /// @brief Molecular s/p shell basis → device 1e + ERI + Löwdin X.
    ///
    /// @param n_shells Number of contracted shells in the molecule.
    /// @param n_ao Total Cartesian AOs (Σ n_cart(L)).
    /// @param n_prim Primitives per shell (uniform; STO-3G = 3).
    /// @param alpha_mol Host [n_shells * n_prim] unnormalized α.
    /// @param coeff_mol Host [n_shells * n_prim] unnormalized c.
    /// @param L_mol Host [n_shells] angular momentum (0 or 1).
    /// @param atom_of_mol Host [n_shells] atom index for each shell center.
    /// @param n_occ Doubly occupied MOs.
    RHFFockDevice(int n_shells, int n_ao, int n_prim, const double* alpha_mol,
                  const double* coeff_mol, const int* L_mol,
                  const int* atom_of_mol, int n_occ);

    /// @brief Ragged Cartesian shells, every l ≤ 4.
    ///
    /// `alpha` / `coeff` are the raw basis-table contraction (not
    /// physically normalized). `nprim[s]` / `prim_off[s]` index that
    /// flat list. The device Hermite engine builds S, T, V, and the ERI.
    /// When `spherical` is true the SCF dimension is the 2l+1 basis and
    /// the Cartesian tensors are sandwiched with CartToSph on device.
    /// @param n_prim_total Length of `alpha` and `coeff`.
    /// @param spherical Spherical-convention basis (def2 / cc) with l ≥ 2.
    RHFFockDevice(int n_shells, int n_ao, const double* alpha,
                  const double* coeff, int n_prim_total, const int* nprim,
                  const int* prim_off, const int* L_mol, const int* atom_of_mol,
                  int n_occ, bool spherical = false);

    /// @brief Allocate the workspace and upload the shell data.
    ///
    /// Geometry independent: every later geometry needs `refresh` only.
    /// @param response Static dipole response workspace, if requested.
    void build(const SolverContext& ctx, SCFWorkspace& ws,
               PolarResponse* response = nullptr);

    /// @brief Recompute the integrals and the orthogonalizer.
    ///
    /// Neither allocates nor waits for the device.
    /// @param box Cell of the Frame; each atom is taken at its periodic image
    ///        nearest to atom 0, so a molecule across a face stays whole.
    /// @param positions_bohr Host positions [Bohr]; null reads the Frame.
    /// @param first_error Device word for the first overlap eigensolver error.
    void refresh(const SolverContext& ctx, const Box& box, SCFWorkspace& ws,
                 EriPairOrder& order, const double* positions_bohr,
                 int* first_error);
    void step(const SolverContext& ctx, SCFWorkspace& ws);
    void destroy(SCFWorkspace& ws);

  private:
    int n_shells_ = 0;
    int n_ao_ = 0;
    int n_prim_ = 0;
    int n_occ_ = 0;

    std::vector<double> alpha_mol_;
    std::vector<double> coeff_mol_;
    std::vector<int> L_mol_;
    std::vector<int> atom_of_mol_;
    /// Ragged primitive counts / offsets. Empty on the uniform STO-3G path.
    std::vector<int> nprim_;
    std::vector<int> prim_off_;
    bool ragged_ = false;
    /// Spherical AO basis: Cartesian integrals, then device c2s.
    bool spherical_ = false;

    void* cublas_handle_ = nullptr;
    double* d_temp_ = nullptr;
    /// Overlap lives on `SCFWorkspace::S` (kept for CDIIS after Löwdin X).
    double* d_T_ = nullptr;
    double* d_V_ = nullptr;
    int* d_ao_start_ = nullptr;
    linalg::EigenSolver overlap_solver_;
    double* d_overlap_values_ = nullptr;
    int* d_overlap_info_ = nullptr;
    PolarResponse* response_ = nullptr;
};

#endif // ATV_HAS_HF

} // namespace internal
} // namespace scf
} // namespace cuda
} // namespace ATV
