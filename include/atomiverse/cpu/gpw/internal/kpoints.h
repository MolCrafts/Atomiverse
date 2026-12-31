/// @file cpu/gpw/internal/kpoints.h
/// @brief Monkhorst-Pack k-point sampling machinery for the GPW RKS / UKS SCF:
///        phased (complex) Bloch lattice sums of the analytic one-electron and
///        GTH nonlocal matrices, per-k pre-summed complex basis-on-grid values
///        for density collocation / potential integration, and the per-k
///        generalized eigensolve `diagonalize_k` (real symmetric or complex
///        Hermitian, using the shared solvers in `cpu/linalg/eigensolve.h`).
///
/// Internal to the GPW SCF.
///
/// Conventions (a mixed convention breaks the Hermiticity of H_k):
///   - Bloch AO:  χ_μ^k(r) = Σ_T e^{i k·T} φ_μ(r − T),  T = (t₁L₁,t₂L₂,t₃L₃),
///     k = 2π diag(1/L) κ with fractional κ ∈ (−1/2, 1/2]³.
///   - Analytic sums: S_k(μν) = Σ_T e^{+2πi κ·t} ⟨φ_μ|φ_ν(·−T)⟩ (image shifts
///     the KET by +T); T_k likewise.
///   - Nonlocal KB:  O_μ^k[A,slot] = ⟨χ_μ^k|p_A⟩ = Σ_T e^{−2πi κ·t}
///     ⟨φ_μ(·−T)|p_A⟩;  V_nl^k(μν) = Σ_A,slot conj(O_μ)·h·O_ν.
///   - Grid values:  χ_μ^k(g) accumulated with e^{−2πi κ·t'} for the unwrapped
///     window cell t' (φ evaluated at r_g + T' is the image T = −T').
///     ρ_k(g) = Σ_μν P^k_μν χ_μ^k(g) conj(χ_ν^k(g));
///     V^k(μν) = Σ_g w V(g) conj(χ_μ^k(g)) χ_ν^k(g).
///
/// The points come from `cpu::electronic::sample_kpoints`.
#pragma once

#include <array>
#include <complex>
#include <exception>
#include <functional>
#include <span>
#include <stdexcept>
#include <variant>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/electronic/k_points.h"
#include "atomiverse/cpu/gpw/gpw.h"           // internal::GpwAtom, GridBasisFunction
#include "atomiverse/cpu/linalg/eigensolve.h" // eigh_hermitian

namespace ATV::cpu::gpw::internal
{

/// @brief Complex dense matrix (row-major), the k-space sibling of RealMatrix.
using CplxMatrix = xt::xtensor<std::complex<double>, 2>;
using SpinMatrices = std::vector<std::vector<CplxMatrix>>; ///< Bloch matrices indexed by spin and k point.

/// Run independent local Bloch operations and propagate failures in mesh order.
template <class Op>
void for_each_k(int first, int nk, int stride, Op op)
{
    std::vector<std::exception_ptr> errors(nk);
#pragma omp parallel for schedule(static)
    for (int ik = first; ik < nk; ik += stride)
    {
        try
        {
            op(ik);
        }
        catch (...)
        {
            errors[ik] = std::current_exception();
        }
    }
    for (const auto& error : errors)
    {
        if (error)
            std::rethrow_exception(error);
    }
}

/// Bloch density C diag(f) C† for the supplied occupied or fractional bands.
CplxMatrix occupied_density_k(const CplxMatrix& C, std::span<const double> occ);

/// @brief Physical reciprocal-space data for one AO Fourier-overlap link.
struct FourierOverlapLink
{
    std::array<double, 3> ket_frac{}; ///< Ket Bloch k in fractional coordinates.
    std::array<double, 3> q_bohr{};   ///< Unwrapped ket-minus-bra step [Bohr⁻¹].
};

/// @brief Exact cross-k AO operators for all requested links in one batch.
///
/// S_link(i,j) = Σ_T exp(2πi ket_frac·t)
///              ∫ a_i(r) b_j(r−T) exp(−i q_bohr·r) d³r.
/// Links with exactly equal Cartesian q share each image-local primitive
/// Fourier integral. Each output retains its original image/primitive sum
/// order. Independent AO rows are parallel; both spin manifolds can borrow
/// the same operators. There is no persistent cache.
/// @param basis Contracted Cartesian Gaussian basis, centers [Bohr].
/// @param radii Per-function Gaussian radii [Bohr].
/// @param L Orthorhombic cell edges [Bohr].
/// @param m Per-axis lattice image half-counts.
/// @param screen Same Gaussian-product pair screen as overlap/kinetic setup.
/// @param links Physical ket k and short Fourier step for every output.
/// @return One row-major nb*nb matrix per link, in input order.
/// @throws std::invalid_argument for incompatible dimensions or invalid
///         cell/image/link parameters. Primitive-domain errors propagate
///         after the row workers join.
std::vector<std::vector<std::complex<double>>> build_fourier_overlap_links(const std::vector<GridBasisFunction>& basis,
                                                                           const std::vector<double>& radii,
                                                                           const double L[3], const int m[3],
                                                                           double screen,
                                                                           std::span<const FourierOverlapLink> links);

/// @brief Add one weighted Bloch density into a real-space image-cell stack.
/// @param P Hermitian row-major density matrix at one sampled k point.
/// @param weight Physical k-point quadrature weight [dimensionless].
/// @param phases exp(-2*pi*i*k.t), in the stack's image-cell order.
/// @param density_stack Accumulator: D[t] += weight * Re(P * phases[t]);
///        one preallocated row-major nb*nb matrix per image cell.
/// @throws std::invalid_argument if matrix or stack shapes do not match.
void accumulate_bloch_density_stack(const CplxMatrix& P, double weight, std::span<const std::complex<double>> phases,
                                    std::vector<std::vector<double>>& density_stack);

/// Collocation phases in the order of the supplied k points and image cells.
std::vector<std::vector<std::complex<double>>> build_bloch_cell_phases(std::span<const electronic::KPoint> kpoints,
                                                                       std::span<const std::array<int, 3>> cells);

/// Real-space density stack from the selected rank-local or complete k set.
std::vector<std::vector<double>> build_bloch_density_stack(const GpwGeometry& geometry,
                                                           std::span<const CplxMatrix> density, std::size_t first_k = 0,
                                                           std::size_t stride = 1);

/// Fold the real-space potential stack with the conjugate collocation phases.
CplxMatrix phase_bloch_potential(int nb, const std::vector<std::vector<double>>& potential,
                                 std::span<const std::complex<double>> phases);

/// Primitive radii shared by analytic Bloch integrals and their derivatives.
class OrbitalSupport
{
  public:
    OrbitalSupport(const std::vector<GridBasisFunction>& basis, double eps_default,
                   std::span<const std::array<GridBasisFunction, 3>> derivatives = {});

    /// Radii [Bohr] in primitive order. Empty spans disable screening.
    [[nodiscard]] std::span<const double> basis(std::size_t mu) const
    {
        return basis_.empty() ? std::span<const double>{} : basis_[mu];
    }
    [[nodiscard]] std::span<const double> derivative(std::size_t mu, int axis) const
    {
        return derivatives_.empty() ? std::span<const double>{} : derivatives_[mu][axis];
    }

  private:
    std::vector<std::vector<double>> basis_;
    std::vector<std::array<std::vector<double>, 3>> derivatives_;
};

/// Add the overlap and kinetic integrals of one image with the supplied primitive supports.
void supported_ST_shift(const GridBasisFunction& a, const GridBasisFunction& b, const std::array<double, 3>& T,
                        double r2, std::span<const double> ra, std::span<const double> rb, double& s_sum,
                        double& t_sum);

/// @brief Build S_k and T_k for every k in ONE lattice-image sweep.
///
/// Pair loop is screened exactly like the Γ build (Gaussian product magnitude
/// ≥ screen keeps a pair; per-image center-distance ≤ reach keeps an image);
/// each surviving per-image real integral is accumulated into every k with its
/// Bloch phase. Hermiticity is enforced by construction (j ≥ i computed,
/// (i,j) → conj into (j,i)).
///
/// @param basis Global contracted basis (image T shifts the ket center by +T).
/// @param radii Per-function eps-radii [Bohr] (`basis_function_radius`).
/// @param L     Orthorhombic cell edges [Bohr].
/// @param m     Per-axis image half-counts (`pair_image_counts`).
/// @param screen Pair screen threshold on the Gaussian product magnitude.
/// @param kpts  Sampled k-points.
/// @param S_k   Out: per-k overlap, resized to kpts.size() (nb × nb).
/// @param T_k   Out: per-k kinetic energy [Hartree].
void build_overlap_kinetic_k(const std::vector<GridBasisFunction>& basis, const std::vector<double>& radii,
                             const double L[3], const int m[3], double screen,
                             const std::vector<electronic::KPoint>& kpts, std::vector<CplxMatrix>& S_k,
                             std::vector<CplxMatrix>& T_k, double eps_default = 0);

/// Add the analytic GTH short-range potential to each Bloch matrix.
void add_local_k(std::vector<CplxMatrix>& matrices, const std::vector<GridBasisFunction>& basis,
                 const std::vector<GpwAtom>& atoms, const double L[3], const std::vector<electronic::KPoint>& kpts,
                 double eps);

/// Differentiate the screened local operator using translation invariance.
void add_local_k_forces(const GpwGeometry& geometry, std::span<const int> owner, std::span<const CplxMatrix> density,
                        double eps, std::vector<std::array<double, 3>>& force);

/// @brief Phased Kleinman-Bylander GTH nonlocal matrices V_nl^k (adds onto
///        `V_k`, which must be pre-sized nb × nb per k).
///
/// Per (basis function, atom) the projector overlaps are Bloch-accumulated
/// over the μ-image sweep once (phase conj(e^{2πi κ·t})), then the separable
/// assembly conj(O_μ)·h·O_ν fills every pair — the same
/// O(nb·prim·proj) precompute shape as the Γ matrices.
///
/// @param V_k   In/out: per-k matrices to add V_nl^k onto.
/// @param basis Global contracted basis.
/// @param atoms GTH centers (nonlocal channels).
/// @param radii Per-function eps-radii [Bohr].
/// @param L     Cell edges [Bohr]. @param mimg Image half-counts.
/// @param screen Drop threshold for negligible projector overlaps.
/// @param kpts  Sampled k-points.
void add_nonlocal_kb_k(std::vector<CplxMatrix>& V_k, const std::vector<GridBasisFunction>& basis,
                       const std::vector<GpwAtom>& atoms, const std::vector<double>& radii, const double L[3],
                       const int mimg[3], double screen, const std::vector<electronic::KPoint>& kpts,
                       double eps_default = 0);

/// Stream Γ force coefficients in atomic units before the density is known.
/// The callback receives atom, Cartesian axis, AO row, AO column and the
/// multiplier of P(row,column), including both symmetric derivatives.
void gamma_projector_force_terms(const GpwGeometry& geometry,
                                 const std::vector<std::array<GridBasisFunction, 3>>& derivatives,
                                 std::span<const int> owner, double screen,
                                 const std::function<void(int, int, int, int, double)>& emit);

/// Contract the derivative of the same separable Bloch operator with P_k.
template <class Matrix>
void add_nonlocal_kb_k_forces(const GpwGeometry& geometry,
                              const std::vector<std::array<GridBasisFunction, 3>>& derivatives,
                              std::span<const int> owner, std::span<const Matrix> density, double screen,
                              std::vector<std::array<double, 3>>& force, double eps_default = 0);

enum class BlochLayout
{
    dense,
    panels
};

/// Exact real and imaginary supports of a spatial block of Bloch values.
struct BlochPanel
{
    std::vector<int> active; ///< Real AO indices, then imaginary AO indices.
    std::vector<double> x;   ///< One column per point, active rows only.
    int nr = 0;              ///< Number of real rows.
    long first = 0;          ///< Offset into the point permutation.
    int count = 0;
};

/// @brief Pre-summed Bloch orbitals, either dense or packed for repeated SCF contractions.
struct KpointBasisGrid
{
    std::vector<std::vector<BlochPanel>> panels; ///< [k][spatial block].
    std::vector<long> gidx;                      ///< Packed-to-grid permutation, empty for dense values.
    /// Dense per-point values: chi[k][a * nb + u] = χ_u^{k_k}(g_a).
    std::vector<std::vector<std::complex<double>>> chi;
    int nb = 0;          ///< basis size.
    long npts = 0;       ///< total grid points.
    double weight = 0.0; ///< grid integration weight per point.

    /// Original grid index of a point in storage order.
    [[nodiscard]] long grid_index(long point) const { return gidx.empty() ? point : gidx[point]; }

    /// Dense point-major values of a packed k point for the force contraction.
    [[nodiscard]] std::vector<std::complex<double>> unpack(std::size_t ik) const;
};

/// @brief Build the per-k pre-summed basis-on-grid values (one window sweep
///        per basis function; Gaussian value reused across k, phase per image).
/// @param grid Uniform density grid. @param basis Global basis.
/// @param kpts Sampled k-points. @param eps Gaussian tail drop threshold.
KpointBasisGrid build_kpoint_basis_grid(const UniformGrid& grid, const std::vector<GridBasisFunction>& basis,
                                        const std::vector<electronic::KPoint>& kpts, double eps,
                                        BlochLayout layout = BlochLayout::dense);

/// @brief Accumulate w_k · ρ_k(r) into `rho` (length npts) from Hermitian P_k.
/// @param kbg Pre-summed basis grid. @param ik k index into the grid.
/// @param P_k Hermitian density matrix at k. @param wk k weight.
void collocate_density_k(const KpointBasisGrid& kbg, int ik, const CplxMatrix& P_k, double wk,
                         std::vector<double>& rho);

/// @brief Integrate V^k(μν) = Σ_g w V(g) conj(χ_μ^k) χ_ν^k for one k.
CplxMatrix integrate_potential_k(const KpointBasisGrid& kbg, int ik, const std::vector<double>& V_r);

/// @brief Canonical-orthogonalization transform for one k:
///        X_k = U_kept diag(s^{−1/2}) with S_k = U diag(s) U†, dropping
///        overlap eigenvalues s < tau (never amplifying near-null directions).
struct KOrth
{
    CplxMatrix X;      ///< nb × m transform, X† S_k X = I_m.
    int n_dropped = 0; ///< dropped directions (s < tau).
    double s_min = 0;  ///< smallest raw overlap eigenvalue.

    /// @param S_k Hermitian overlap at k. @param tau Keep threshold.
    /// @throws std::runtime_error when every direction would drop, or when
    ///         s_min < −1e−8 (a Bloch overlap cannot have a negative
    ///         eigenvalue — the lattice sum would be wrong).
    KOrth(const CplxMatrix& S_k, double tau);
};

/// @brief Share of the electrons in each basis function of a superposition of neutral atoms.
///
/// The first radial contraction of each angular momentum is filled before
/// additional contractions, with equal electrons in the magnetic sublevels.
/// @param atoms Atoms in the order of the basis.
/// @param orth Orthonormal directions of every k point.
/// @return One share per basis function, with a sum of 1. Empty when a diagonal
///         density would fill a dropped direction, when a basis has no shell
///         labels, or when it cannot hold the valence electrons.
std::vector<double> atomic_shares(const std::vector<GpwAtom>& atoms, const std::vector<KOrth>& orth);

/// @brief Diagonal density at one k point with Tr(P S) equal to `electrons`.
/// @param shares Result of `atomic_shares`, not empty.
/// @param electrons Number of electrons of the spin channel.
/// @param S_k Overlap at k.
CplxMatrix atomic_density_k(const std::vector<double>& shares, double electrons, const CplxMatrix& S_k);

/// @brief Diagonalize H_k in the canonical-orthogonal basis:
///        (X† H X) C' = C' ε, C = X C'. Returns ascending ε and C (nb × m).
std::pair<std::vector<double>, CplxMatrix> diagonalize_k(const CplxMatrix& H_k, const KOrth& orth);

/// @brief Natural orbitals of a Bloch density: \(P_k S_k c = n c\), solved as
///        \(X^\dagger (S_k P_k S_k) X\,c' = n\,c'\), \(c = X c'\) — the
///        complex sibling of `linalg::natural_orbitals`. Diagonalizing \(P_k\)
///        itself against \(S_k\) would differ by \(S_k^{-1}\).
/// @param P_k Hermitian Bloch density (dimensionless), nb × nb.
/// @param S_k Hermitian Bloch overlap (dimensionless), nb × nb.
/// @param orth Canonical orthogonalizer of `S_k`.
/// @return Ascending occupations [dimensionless] and S-orthonormal natural
///         orbitals (nb × m); the most occupied are the rightmost columns.
std::pair<std::vector<double>, CplxMatrix> natural_orbitals_k(const CplxMatrix& P_k, const CplxMatrix& S_k,
                                                              const KOrth& orth);

/// @brief k-space DIIS error vector e = X†(H P S − S P H)X — the complex
///        sibling of `linalg::diis_error`; → 0 at self-consistency.
CplxMatrix k_diis_error(const CplxMatrix& H, const CplxMatrix& P, const CplxMatrix& S, const CplxMatrix& X);

/// @brief k-summed Pulay DIIS on the per-k KS matrices.
///
/// One shared extrapolation: B_ij = Σ_{s,k} |w_k| Re Tr(e_i^{s,k}† e_j^{s,k}) with the
/// commutator residual of each spin s at k. This is the
/// k-point generalization of the Γ `linalg::internal::DIISMixer`. The magnitudes
/// define a nonnegative residual norm for signed quadrature rules.
class KDiis
{
  public:
    using Reducer = std::function<void(double*, int)>;
    /// @param max_vectors History depth (≥ 1). @param weights k weights.
    /// @param H Hamiltonian layout, including empty matrices for non-owned k points.
    /// @param e Residual layout in the retained orthogonal basis at each k point.
    /// @param sum Optional in-place reduction of the packed Pulay block.
    KDiis(int max_vectors, std::vector<double> weights, const SpinMatrices& H, const SpinMatrices& e, Reducer sum = {});

    /// @brief Save physical matrices and extrapolate all spins with the same coefficients.
    /// @param[in,out] H Hamiltonians [Ha], unchanged during warm-up or on a singular solve.
    /// @param e Orthonormal commutator residuals [Ha]. Both layouts stay fixed throughout the SCF.
    void step(SpinMatrices& H, const SpinMatrices& e);

  private:
    std::vector<double> weights_;
    Reducer sum_;
    std::vector<SpinMatrices> h_hist_;
    std::vector<SpinMatrices> e_hist_;
    std::size_t first_ = 0;
    std::size_t count_ = 0;
    linalg::RealMatrix local_gram_;
    std::vector<double> packed_;
    std::vector<double> augmented_;
};

} // namespace ATV::cpu::gpw::internal
