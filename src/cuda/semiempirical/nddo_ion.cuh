/// @file cuda/semiempirical/nddo_ion.cuh
/// @brief SCF and orbital response of one small closed-shell ion, each in a single kernel.
#pragma once
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"
#include "nddo_pulay.cuh"

namespace ATV::cuda::semiempirical::internal
{
inline constexpr int ion_width = NddoWorkspace::kMaxUhfOrbitals;

// What the blocks tell each other at a barrier. One block per orbital.
struct IonExchange
{
    double energy[ion_width], delta[ion_width], gram[ion_width][pulay_depth];
    Verdict verdict;
};

// All matrices are n by n in full storage, by columns.
struct IonSystem
{
    int n, n_atoms, occupied;
    NddoPairs pairs;
    const NDDOAtom* atoms;
    const double *tiles, *hcore;
    double *density, *fock;
    double* orbitals;  // Orthonormal up to FP32 roundoff at the start.
    double* mixed;     // The extrapolated Fock matrix.
    double* projector; // Half the density.
    double* coupling;  // The Fock matrix in the basis of the orbitals.
    double* defect;    // The unit matrix minus the overlap of the orbitals.
    PulayHistory* history;
    IonExchange* exchange;
    NddoMetrics *metrics, *checks;
};

/// @brief Iterate from system.fock and system.orbitals until the criterion, a stop or an outside policy.
///
/// Sets @p loop and @p retry when no gap separates the occupied orbitals of
/// system.mixed. The next launch then takes the eigenvectors that the caller
/// left in system.orbitals.
void launch_ion_scf(const IonSystem& system, cudaStream_t stream, cudaGraphConditionalHandle loop,
                    cudaGraphConditionalHandle retry);

/// @brief Relax the converged orbitals in their own field, for the forces.
///
/// @p relaxed gets the density, or the accepted one when the steps do not contract.
/// @p levels gets the eigenvalues of system.fock without order, valid when
/// NddoMetrics::levels_ready is set.
void launch_ion_response(const IonSystem& system, double* relaxed, double* levels, cudaStream_t stream);
} // namespace ATV::cuda::semiempirical::internal
