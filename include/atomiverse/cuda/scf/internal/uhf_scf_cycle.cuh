/// @file cuda/scf/internal/uhf_scf_cycle.cuh
/// @brief internal::UhfScfCycle — private UHF workspace assembly.
///
/// Owned only by `cuda::scf::UHF`. Not a Driver and not a loop: the SCF
/// iteration is `cuda::Driver<scf::Phase>`. One stage per call.
///
/// The stages are:
///   - density: P^σ = C_occ^σ (C_occ^σ)^T (occupation 1)
///   - potential: V^σ = J[Pα+Pβ] − K[P^σ]
///   - energy: e1 = Tr(h Pα)+Tr(h Pβ), e2 = ½ Tr(Vα Pα)+½ Tr(Vβ Pβ)
///   - occupation: lowest n_α / n_β eigenvectors
///   - level shift: per spin, after DIIS
///   - guess: ½ P_MINAO for each spin; Hcore when an element has no MINAO table
///   - DIIS: one Pulay solve for both spin errors
///
/// k-points, relativistic Hamiltonians, density fitting and the Hessian are not
/// members of this type.
#pragma once
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/scf/internal/eri_pair_order.cuh"

#include <memory>
#include <utility>

#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/scf/internal/hf_control.cuh"
#include "atomiverse/cuda/scf/scf_workspace.cuh"

namespace ATV::cuda::scf::internal
{

class DeltaScf;
class EigenSolver;
class DIISMixer;
class UHFFockDevice;
class UHFDensity;
class ConvergenceCheck;
class UhfMinaoGuess;

/// @brief Beta-spin matrices. Alpha lives on `SCFWorkspace` between stages.
struct UhfBeta
{
    prec_t* H = nullptr;
    prec_t* P = nullptr;
    prec_t* P_old = nullptr;
    prec_t* C = nullptr;
    prec_t* C_prime = nullptr;
    prec_t* eig = nullptr;
    prec_t* work = nullptr;
    prec_t* F_prime = nullptr;
    int n_occ = 0;
};

/// @brief Private CUDA UHF workspace (device integrals only).
class UhfScfCycle
{
  public:
    /// @brief STO-3G s/p shell list already packed by the driver.
    UhfScfCycle(int n_shells, int n_ao, int n_prim, const double* alpha_mol, const double* coeff_mol, const int* L_mol,
                const int* atom_of_mol, int n_alpha, int n_beta, double tol, double level_shift,
                const int* atomic_numbers, int natm);
    ~UhfScfCycle();

    /// @copydoc RhfScfCycle::build
    void build(void* stream, cuda::Frame& frame);
    /// @copydoc RhfScfCycle::refresh
    void refresh(void* stream, cuda::Frame& frame, const Box& box, EriPairOrder& order,
                 const double* positions_bohr = nullptr);
    /// @brief Reset DIIS and seed both densities.
    void begin(void* stream);
    /// @brief Device record of the current solve.
    [[nodiscard]] const HfStatus* status() const { return control_->status(); }
    /// @copydoc RhfScfCycle::iterate
    template <class Step>
    HfStatus iterate(cuda::Frame& frame, int cap, Step&& step)
    {
        return control_->iterate(workspace_, &beta_, &frame.scalars->energy, cap, std::forward<Step>(step));
    }
    /// @brief Occupation rule of an excited solve, nullptr for the ground state. The caller owns it.
    void set_delta(DeltaScf* delta) { delta_ = delta; }
    /// @brief Start the excited solve of `delta` from the accepted orbitals.
    void promote(void* stream, int from, int to);
    void step_fock(void* stream, cuda::Frame& frame, int step);
    void step_mix(void* stream, cuda::Frame& frame, int step);
    void step_diagonalize(void* stream, cuda::Frame& frame, int step);
    void step_density(void* stream, cuda::Frame& frame, int step);
    void step_check(void* stream, cuda::Frame& frame, int step);
    void destroy();

    [[nodiscard]] const SCFWorkspace& workspace() const { return workspace_; }
    [[nodiscard]] const UhfBeta& beta() const { return beta_; }

  private:
    DeltaScf* delta_ = nullptr;
    double tol_;
    double level_shift_ = 0.0;
    bool built_ = false;

    SCFWorkspace workspace_;
    UhfBeta beta_;

    std::unique_ptr<HfControl> control_;
    std::unique_ptr<EigenSolver> eigen_;
    std::unique_ptr<DIISMixer> diis_alpha_;
    std::unique_ptr<DIISMixer> diis_beta_;
    std::unique_ptr<UHFFockDevice> fock_;
    std::unique_ptr<UHFDensity> density_;
    std::unique_ptr<ConvergenceCheck> convergence_;
    std::unique_ptr<UhfMinaoGuess> guess_;
};

} // namespace ATV::cuda::scf::internal
