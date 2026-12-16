/// Fixed-Miller PW device operator energies and cell virials. No SCF or total stress.
#pragma once
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <atomiverse/cuda/device/compat/cufft.h>
#include <cstddef>

namespace ATV::cuda::pw::internal {
// Borrow device storage and the method/backend's current stream. Geometry-only
// radial jets may be constructed from immutable CPU NcPotentialData and uploaded
// during cold setup; that setup is not a device-only path. No Driver/SCF state
// is owned here. All scalars and tables use FP64 physical atomic units.
//
// Deformation keeps C, f and Miller modes fixed: q'=F^-T q, R'=F R,
// Omega'=det(F)Omega, rho'_G=rho_G/det(F). Density G lists are Gamma-centred;
// wave-vector lists include their k shift. No Gamma doubling is applied.
//
// Full W_ab=-dE/depsilon_ab in Hartree. Keep all nine diagnostic lanes;
// never symmetrize away a missing angular derivative or phase mistake.
struct FrozenOperatorVirial {
    double energy_ha;
    double virial_ha[9];
};
struct FrozenReciprocalView {
    const double *x, *y, *z;
    int count;
};
struct FrozenBandDeviceView {
    const cufftDoubleComplex* C; // column-major countG x bands, normalized
    const double* f;             // signed, includes spin factor exactly once
    int bands;
    double k_weight; // use as supplied; never abs/positive-only screening
};
struct FrozenLocalDeviceView {
    // Tables are [species][G].
    const double* value; // v(g)=U(g)/Omega, including production G0 finite part
    const double* slope; // dv/dg at fixed Omega, exact same radial quadrature
    const cufftDoubleComplex* structure; // sum over atoms of each species
    int species_count;
};
struct FrozenProjectorColumn {
    int atom, l, m, projector;
    int block_first,
        block_size; // same atom,l,m; all radial projectors in block
    int species;
};
struct FrozenProjectorSpecies {
    std::size_t radial_offset;   // first projector in R and slope_over_q
    std::size_t coupling_offset; // first entry in D
    int projector_count;
};
struct FrozenNonlocalDeviceGeometry {
    FrozenReciprocalView q;     // k+G, not the density sphere G
    const double* R;            // raw radial regularized R_l(q), [projector][G]
    const double* slope_over_q; // R'_l(q)/q, regular also at q=0
    const double* D; // immutable original full symmetric D_ij, Ha, row-major
    const double* positions; // [atom][xyz], Bohr
    const FrozenProjectorColumn* columns;
    const FrozenProjectorSpecies* species;
    int species_count, column_count;
    double prefactor; // 4*pi/sqrt(Omega), included exactly once
};
struct FrozenNonlocalDeviceScratch {
    cufftDoubleComplex* B; // countG x column_count; reused for the band adjoint
    cufftDoubleComplex* c; // column_count x bands
    cufftDoubleComplex* Dc;
    cufftDoubleComplex* eta;
};
// Caller zeros each output before a complete accumulation. The complete original
// symmetric D is used, including signed/off-diagonal elements and every radial
// prefix. There is no amplitude or occupation screening. As for the corresponding
// CPU operator, arbitrary exponent rescaling requires representable intermediates.
// Hartree alone retains the existing Poisson g^2<1e-16 zero-mode exclusion.
//
// Geometry columns must be cold-validated: l in [0,2], m in [0,2l], valid atom and
// species-local projector indices, and each contiguous block contains exactly
// the radial projectors of one (atom,l,m). D packs a square block per species;
// R and slope each pack one countG row per radial projector; positions have
// 3*atom_count. No per-atom dense derivative tensor is retained.
// Scratch extents: B=countG*column_count, each of c/Dc/eta=column_count*bands.
// Scratch and output must not alias each other or the read-only inputs. The
// supplied cuBLAS handle must already use the supplied stream and HOST pointer
// mode; it is never reconfigured here. Calls validate host shapes/metadata before
// launching, then enqueue asynchronously; the caller owns the final error fence.
// Borrowed inputs,
// outputs, BLAS handle and stream must remain live until the stream finishes.
// No allocations or host/device copies occur in these operator calls.
void kinetic_frozen_virial(FrozenReciprocalView q, FrozenBandDeviceView state,
                           FrozenOperatorVirial* output, cudaStream_t);
void hartree_frozen_virial(FrozenReciprocalView G,
                           const cufftDoubleComplex* rho, double omega,
                           FrozenOperatorVirial* output, cudaStream_t);
void local_potential_frozen_virial(FrozenReciprocalView G,
                                   const cufftDoubleComplex* rho, double omega,
                                   FrozenLocalDeviceView geometry,
                                   FrozenOperatorVirial* output, cudaStream_t);
/// @brief NLCC core strain term W_ab += Ω Σ_G Re[V*(G) s(G)] G_a G_b [Ha]
///        (CPU `CoreCorrection::add_virial`, QE stres_cc); energy lane 0.
///        The core volume term already sits in the augmented XC virial.
/// @param G Density sphere.
/// @param potential Final XC potential V_xc(G) [Ha] (spin average).
/// @param slope_over_g Σ_a e^{−iG·R_a} f′_s(|G|)/|G| [Bohr⁻¹], 0 at G = 0.
/// @param omega Cell volume [Bohr³].
/// @param output Accumulated (not overwritten) virial.
void core_charge_frozen_virial(FrozenReciprocalView G,
                               const cufftDoubleComplex* potential,
                               const cufftDoubleComplex* slope_over_g,
                               double omega, FrozenOperatorVirial* output,
                               cudaStream_t);
// Shared projection for force and tensor consumers. Packed rows may contain
// independent spin blocks: no cross-band or cross-spin contractions occur, and
// no inter-spin orthogonality or bands<=countG restriction is imposed here.
// Projection initializes B, c and Dc. The derivative call overwrites B with
// the weighted band adjoint. Pass null for an unrequested virial or force.
// Forces accumulate into caller-zeroed [atom][xyz] storage in Ha/Bohr.
// Only the virial requires radial slopes. Empty dimensions are a no-op.
void project_frozen_nonlocal(FrozenNonlocalDeviceGeometry geometry,
                             FrozenBandDeviceView state,
                             FrozenNonlocalDeviceScratch scratch,
                             cublasHandle_t blas, cudaStream_t stream);
void add_projected_nonlocal_derivatives(FrozenNonlocalDeviceGeometry geometry,
                                        FrozenBandDeviceView state,
                                        FrozenNonlocalDeviceScratch scratch,
                                        cublasHandle_t blas,
                                        FrozenOperatorVirial* output,
                                        double* forces, cudaStream_t stream);
void nonlocal_frozen_virial(FrozenNonlocalDeviceGeometry geometry,
                            FrozenBandDeviceView state,
                            FrozenNonlocalDeviceScratch scratch,
                            cublasHandle_t blas, FrozenOperatorVirial* output,
                            cudaStream_t stream);
} // namespace ATV::cuda::pw::internal
