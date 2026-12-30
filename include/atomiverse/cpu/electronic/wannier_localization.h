/// @file cpu/electronic/wannier_localization.h
/// @brief Maximally localized Wannier functions from link matrices alone.
///
/// The Marzari–Vanderbilt functional (Marzari & Vanderbilt, Phys. Rev. B 56,
/// 12847 (1997), MV below) needs only the overlaps
/// \(M_{mn}^{(\mathbf k,\mathbf b)}=\langle u_{m\mathbf k}|
/// u_{n,\mathbf k+\mathbf b}\rangle\) between neighbouring k-points, so the
/// plane-wave and the Gaussian-basis methods share this code and differ in how
/// they compute \(M\).
#pragma once

#include <array>
#include <span>
#include <vector>

#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/linalg/matrix.h"

namespace ATV::cpu::electronic
{

/// @brief Trial orbitals exp(−α|r−τ|²) that give a localization its first gauge.
struct GaussianProjection
{
    /// @brief Exponent α [Å⁻²], > 0.
    double alpha_ang = 1.0;
    /// @brief Centers τ [Å], one per Wannier function of a spin channel. Empty
    ///        selects the bond midpoints of a two-atom diamond cell.
    std::vector<std::array<double, 3>> centers;
};

/// @brief One pair ±b of the finite-difference star of a k-mesh.
struct StarVector
{
    std::array<int, 3> step;      ///< b in mesh steps along the b_i axes.
    std::array<double, 3> b_cart; ///< b, Cartesian [1/Å].
    double weight;                ///< Weight of each of +b and −b [Å²].
};

/// @brief One link k → k+b. The reverse link is its adjoint and is implied.
struct WannierLink
{
    int from; ///< Index of k.
    int to;   ///< Index of the mesh point equivalent to k+b.
    int star; ///< Index into `WannierMesh::star`.
    /// Integer reciprocal vector G with k+b = k(to) + G.
    std::array<int, 3> umklapp;
};

/// @brief Finite-difference star and links of a uniform k-mesh.
///
/// \(\sum_{\mathbf b} w_b\,b_\alpha b_\beta=\delta_{\alpha\beta}\)
/// holds exactly for every cell and mesh. The star is the Selling
/// decomposition of the metric of the supercell \(N_i\mathbf a_i\), whose
/// reciprocal lattice is the mesh: with an obtuse superbase
/// \(\mathbf e_0\ldots\mathbf e_3\) of it, each pair \(i<j\) contributes the reciprocal vector orthogonal to
/// the other two members with weight \(-\mathbf e_i\cdot\mathbf e_j\ge0\).
/// Orthorhombic cells keep the three axis pairs with \(w=1/(2b^2)\), and no
/// cell needs more than six pairs.
struct WannierMesh
{
    /// @brief Build the star and find the neighbours.
    /// @param k_frac Fractional k-points of the complete `mesh`, any order
    ///        and any common shift (dimensionless).
    /// @param mesh Subdivisions of each reciprocal axis (≥ 1).
    /// @param cell Lattice vectors as columns [Å].
    /// @throws std::invalid_argument for a singular cell or when `k_frac` is
    ///         not such a mesh.
    WannierMesh(std::span<const std::array<double, 3>> k_frac, const std::array<int, 3>& mesh, const Mat3& cell);

    /// Star vectors. The steps of the first three form a basis of the mesh.
    std::vector<StarVector> star;
    std::vector<WannierLink> links; ///< `star.size()` links per k-point.
    int n_kpts;                     ///< Number of k-points.
};

/// @brief Centres and spreads of a gauge.
struct WannierSpread
{
    std::vector<std::array<double, 3>> centers; ///< ⟨r⟩_n [Å].
    std::vector<double> spreads;                ///< ⟨r²⟩_n − |⟨r⟩_n|² [Å²].
    double total = 0;                           ///< Σ_n Ω_n [Å²].
    /// Phase of M_nn on the branch of its centre [rad], `[link][n]`.
    std::vector<std::vector<double>> phases;
};

/// @brief Centres and spreads from link matrices (MV Eq. 31).
///
/// The phase of each link is taken on the branch \(-\mathbf b\cdot\mathbf r_n\)
/// of one common centre, so vectors of a non-orthogonal star agree with one
/// another. The centre is one member of its class modulo the supercell. A
/// vanishing \(M_{nn}\), which symmetry can cause in unlocalized bands, has no
/// phase and leaves the centre where the other links put it.
/// @param mesh Links.
/// @param overlaps Link matrices \(M\), n × n, in the order of `mesh.links`.
/// @return Centres, spreads and phases.
/// @throws std::invalid_argument when the number of matrices differs from the
///         number of links or they are not square and of one size.
WannierSpread wannier_spread(const WannierMesh& mesh, std::span<const linalg::CplxMatrix> overlaps);

/// @brief Gradient of the total spread (MV Eqs. 46–52).
///
/// With \(U(\mathbf k)\to U(\mathbf k)e^{-\alpha D(\mathbf k)}\) the spread
/// changes at the rate \(-N_k^{-1}\sum_{\mathbf k}
/// \operatorname{Re}\operatorname{tr}G^\dagger D\).
/// @param mesh Links.
/// @param overlaps Link matrices in the current gauge.
/// @param spread `wannier_spread` of the same matrices.
/// @return Anti-Hermitian G(k) [Å²], one matrix per k-point.
/// @throws std::invalid_argument when a diagonal element vanishes: the spread
///         has no derivative there.
std::vector<linalg::CplxMatrix> wannier_gradient(const WannierMesh& mesh, std::span<const linalg::CplxMatrix> overlaps,
                                                 const WannierSpread& spread);

/// @brief Gauge-invariant part Ω_I of the spread [Å²].
/// @param mesh Links.
/// @param overlaps Link matrices in any gauge.
/// @return Ω_I [Å²].
double wannier_invariant_spread(const WannierMesh& mesh, std::span<const linalg::CplxMatrix> overlaps);

/// @brief Unitary matrix closest to a projection matrix, \(A(A^\dagger
///        A)^{-1/2}\), from the singular value decomposition.
/// @param projection Square matrix ⟨ψ_m|g_n⟩ (dimensionless).
/// @return Unitary matrix.
/// @throws std::invalid_argument when the trial functions are linearly
///         dependent on the bands.
linalg::CplxMatrix unitary_from_projection(const linalg::CplxMatrix& projection);

/// @brief Result of `localize_wannier`.
struct WannierLocalization
{
    WannierSpread spread;   ///< Centres and spreads at the end.
    double invariant = 0;   ///< Gauge-invariant spread [Å²].
    double identity = 0;    ///< Total spread of the input bands [Å²].
    int iterations = 0;     ///< Line searches done.
    bool converged = false; ///< Largest gradient element fell below `tol`.
};

/// @brief Minimize the total spread by conjugate gradients.
/// @param mesh Links.
/// @param overlaps Link matrices between the input bands.
/// @param gauge Starting U(k), one unitary matrix per k-point.
/// @param max_iter Limit on line searches. 0 only evaluates the start.
/// @param tol Stop when every |G_mn(k)| is below this value [Å²].
/// @param step First trial step in units of \(1/(4\sum_{\mathbf b}w_b)\)
///        (dimensionless). The accepted step follows from the slope there.
/// @return Final centres and spreads. `converged` is true for `max_iter == 0`.
WannierLocalization localize_wannier(const WannierMesh& mesh, std::span<const linalg::CplxMatrix> overlaps,
                                     std::vector<linalg::CplxMatrix> gauge, int max_iter, double tol, double step);

} // namespace ATV::cpu::electronic
