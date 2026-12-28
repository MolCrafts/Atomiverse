/// @file cpu/linalg/eigensolve.h
/// @brief Dense eigenproblem toolbox behind the self-consistent-field (SCF)
///        loop: symmetric matrix powers, basis orthogonalization, and the
///        symmetric, generalized, nonsymmetric and complex-Hermitian solvers.
///
/// **The central equation.** A mean-field electronic-structure method reduces to
/// \(F C = S C \varepsilon\): the Fock (or Kohn–Sham) matrix \(F\) [Hartree]
/// expanded in a basis that is *not* orthogonal, so the overlap matrix \(S\)
/// (dimensionless) appears on the right — a *generalized* symmetric
/// eigenproblem. \(C\) holds the orbital coefficients (dimensionless, one
/// eigenvector per column) and \(\varepsilon\) the orbital energies [Hartree].
/// Two routes are provided, and they agree: transform to an orthogonal basis
/// with \(X\) such that \(X^\top S X = I\) and diagonalize \(X^\top F X\)
/// (`build_orthogonalization_matrix` / `CanonicalOrth` + `diagonalize_fock`), or
/// call LAPACK's generalized solver directly
/// (`diagonalize_fock_generalized`, dsygvd).
///
/// **What else lives here.** `sym_power` (the eigenvalue-clamped symmetric
/// matrix power \(M^p\) that backs Löwdin's \(S^{-1/2}\) and the linear-response
/// \((A\pm B)^{\pm1/2}\) transforms), `CanonicalOrth` (orthogonalization that
/// *drops* near-linearly-dependent basis directions instead of amplifying them),
/// `eig_nonsymmetric` (real nonsymmetric, LAPACK dgeev — for response
/// eigenproblems that are not Hermitian) and `eigh_hermitian` (complex
/// Hermitian, LAPACK zheevd — for k-point/Bloch matrices).
///
/// Method-agnostic dense linear algebra: consumed by `cpu::scf`, `cpu::gpw`
/// (including its k-point branch), `cpu::semiempirical`, and — through
/// `cpu::linalg::herm_function` in `cpu/linalg/orbital_tangent.h` — by the
/// `cpu::electronic` propagators.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/cpu/linalg/internal/cdiis_product.h"
#include "atomiverse/cpu/linalg/matrix.h"

extern "C" {
// Direct LAPACK binding for the generalized symmetric eigensolver. We do NOT go
// through xt::linalg::eigh(F, S): its workspace query (LWORK=-1) is broken in the
// LAPACK 3.12.1 bundled with OpenBLAS 0.3.32 (xSYGVD writes WORK(1)=0 on query,
// so the follow-up call aborts with "parameter number 11 had an illegal value").
// Passing the documented workspace sizes explicitly sidesteps the query entirely.
void dsygvd_(const int* itype, const char* jobz, const char* uplo, const int* n,
             double* a, const int* lda, double* b, const int* ldb, double* w,
             double* work, const int* lwork, int* iwork, const int* liwork,
             int* info);

// Direct LAPACK binding for the real nonsymmetric eigensolver, used by the
// non-Hermitian response spectra of time-dependent Hartree-Fock (TDHF),
// the algebraic diagrammatic construction (ADC), and equation-of-motion
// coupled-cluster singles-and-doubles (EOM-CCSD). Same rationale as dsygvd_ above:
// the bundled LAPACK's LWORK=-1 workspace query is unreliable, so we size the
// workspace from the documented minimum explicitly and never issue a query.
void dgeev_(const char* jobvl, const char* jobvr, const int* n, double* a,
            const int* lda, double* wr, double* wi, double* vl, const int* ldvl,
            double* vr, const int* ldvr, double* work, const int* lwork,
            int* info);

// Direct LAPACK binding for the complex Hermitian eigensolver, used by the
// k-point (Bloch) branches of GPW and by the Hermitian matrix functions of the
// S-metric orbital primitives. Same rationale as dsygvd_ above: the bundled
// LAPACK's LWORK=-1 workspace query is broken, so the documented minimum
// workspace is passed explicitly and no query is ever issued.
//
// The COMPLEX*16 arrays A and WORK are spelled `double*`, not
// `std::complex<double>*`, so this declaration is type-identical to the one
// xtensor-blas's bundled cxxlapack emits from the same header we include above
// (`xflens/cxxlapack/netlib/interface/lapack.in.h`: `DOUBLE_COMPLEX *A` with
// `typedef double DOUBLE_COMPLEX`). C language linkage makes the two the same
// entity across namespaces, so any spelling difference is a conflicting
// declaration — which is exactly why the dsygvd_/dgeev_ bindings above spell
// their parameters in cxxlapack's char/int/double vocabulary too. Callers pass
// `reinterpret_cast<double*>(z)`, which is well-defined: a
// std::complex<double> array is layout-compatible with interleaved re/im
// doubles, i.e. Fortran's COMPLEX*16 storage.
void zheevd_(const char* jobz, const char* uplo, const int* n, double* a,
             const int* lda, double* w, double* work, const int* lwork,
             double* rwork, const int* lrwork, int* iwork, const int* liwork,
             int* info);
}

namespace ATV {
namespace cpu {
namespace linalg {

namespace internal {
// U diag(lambda^p) scales columns. Reuse the overlap eigensystem when
// canonical and symmetric orthogonalizers are needed together.
inline RealMatrix power_from_eigenpairs(const auto& lambda, const auto& U,
                                        double p, double floor,
                                        std::string_view label) {
    const int n = static_cast<int>(U.shape(0));
    RealMatrix scaled = U;
    for (int i = 0; i < n; ++i) {
        const double lam_eff = std::max(lambda(i), floor);
        const double value = std::pow(lam_eff, p);
        if (!std::isfinite(value))
            throw std::runtime_error(
                std::string(label) + ": non-finite eigenvalue power ("
                + std::to_string(lam_eff) + "^" + std::to_string(p)
                + ") — raise floor to bound the near-null direction");
        for (int j = 0; j < n; ++j)
            scaled(j, i) *= value;
    }
    RealMatrix result = RealMatrix::from_shape(scaled.shape());
    cdiis_product('N', 'T', n, n, n, scaled.data(), n, U.data(), n,
                  result.data(), n);
    return result;
}
} // namespace internal

/// @brief Symmetric matrix power M^p for a real symmetric matrix.
///
/// Eigendecompose M = U diag(λ) Uᵀ (LAPACK dsyevd via `xt::linalg::eigh`,
/// ascending eigenvalues), clamp each eigenvalue from below
/// (λ_eff = max(λ, floor)) so a p < 0 exponent cannot amplify a near-null
/// direction, then reassemble U diag(λ_eff^p) Uᵀ. Backs the Löwdin S^{-1/2}
/// orthogonalizer and the (A±B)^{±1/2} transforms of Casida linear-response /
/// random-phase-approximation (RPA) theory (the `floor` variant is what
/// time-dependent Hartree-Fock uses to tame near-null modes).
/// Header-inline free math with no owning type — the factory-ban exception for
/// ownerless pure math.
///
/// @param M     Real symmetric matrix, n × n (dimensionless or Hartree,
///              matrix-dependent). Read-only; the eigensolver copies internally.
/// @param p     Exponent applied to each clamped eigenvalue (dimensionless).
/// @param floor Lower clamp applied to the eigenvalues before exponentiation
///              (same units as M's eigenvalues); default 0.0 pins negative
///              eigenvalues to 0 but leaves positive ones untouched.
/// @param label Diagnostic tag folded into any error message.
/// @return M^p as a symmetric n × n matrix (units = M-eigenvalue-units^p).
/// @throws std::runtime_error when the clamp still yields a non-finite entry
///         (e.g. 0^p with p < 0 under the default floor) — no fallback value.
inline RealMatrix sym_power(const RealMatrix& M, double p, double floor = 0.0,
                            std::string_view label = "sym_power") {
    auto [lambda, U] = xt::linalg::eigh(M);
    return internal::power_from_eigenpairs(lambda, U, p, floor, label);
}

/// @brief Canonical orthogonalization of an overlap matrix with
///        eigenvalue thresholding. Direct instantiation — no factory
///        function: construction performs the eigendecomposition.
///
/// Eigendecompose S = U s Uᵀ (dimensionless overlap eigenvalues,
/// ascending), keep the directions with s_i >= tau, and form the
/// rectangular transform X = Ũ s̃^{-1/2} (n × m, m <= n) satisfying
/// XᵀSX = I_m. Near-linear-dependent directions (s_i → 0) are dropped
/// instead of amplified, which is what keeps Roothaan–Hall solvable when
/// the basis approaches linear dependence.
struct CanonicalOrth {
    RealMatrix X;      ///< n × m transform, XᵀSX = I_m (dimensionless).
    int n_dropped = 0; ///< Number of eigen-directions dropped (s_i < tau).
    double s_min = 0;  ///< Raw smallest eigenvalue of S, before filtering.
    /// @brief Löwdin S^{-1/2} (n × n, dimensionless), computed in the
    ///        constructor from the same eigenpairs as X and
    ///        cached here so callers that want the symmetric orthogonalizer on
    ///        a healthy basis do not recompute it. Populated only when
    ///        n_dropped == 0 (empty otherwise — a filtered basis has no
    ///        meaningful full-rank S^{-1/2}). Bit-identical to
    ///        `build_orthogonalization_matrix(S)`: both use the same
    ///        eigenpair scaling and reconstruction.
    RealMatrix lowdin;

    /// @brief Eigendecompose and threshold.
    /// @param S   Symmetric overlap matrix (dimensionless), n × n. Read-only.
    /// @param tau Keep-threshold on the raw S eigenvalues (dimensionless);
    ///            s_i >= tau is kept. tau <= 0 disables filtering (all n
    ///            columns kept). PySCF >= 2.13 uses 1e-6 on S eigenvalues;
    ///            Atomiverse's SCF default is 1e-8 (mean-field lindep_threshold).
    /// @throws std::runtime_error when every column would be dropped
    ///         (no fallback values).
    CanonicalOrth(const RealMatrix& S, double tau) {
        const int n = static_cast<int>(S.shape(0));
        auto [s_eig, U] = xt::linalg::eigh(S); // ascending eigenvalues
        s_min = s_eig(0);

        int first_kept = 0;
        if (tau > 0) {
            while (first_kept < n && s_eig(first_kept) < tau)
                ++first_kept;
        }
        n_dropped = first_kept;
        const int m = n - n_dropped;
        if (m == 0)
            throw std::runtime_error(
                "CanonicalOrth: every overlap eigenvalue below tau="
                + std::to_string(tau) + " (s_max="
                + std::to_string(s_eig(n - 1)) + ") — no basis left");

        X = xt::zeros<double>({n, m});
        for (int j = 0; j < m; ++j) {
            const double inv_sqrt = 1.0 / std::sqrt(s_eig(first_kept + j));
            for (int i = 0; i < n; ++i)
                X(i, j) = U(i, first_kept + j) * inv_sqrt;
        }
        if (n_dropped == 0)
            lowdin = internal::power_from_eigenpairs(s_eig, U, -0.5, 0.0,
                                                     "sym_power");
    }
};

/// @brief Build the symmetric (Löwdin) orthogonalization matrix X = S^{-1/2}.
///
/// \(X^\top S X = I\), and among all such transforms this one mixes the original
/// basis functions least. Thin alias of `sym_power(S, -0.5)`, kept because
/// "\(S^{-1/2}\)" is what the SCF literature calls it — ownerless pure math, not
/// a factory for a type (the same factory-ban exception `sym_power` documents).
/// @param S Symmetric positive-definite overlap matrix (dimensionless), n × n.
/// @return X = S^{-1/2} (n × n, dimensionless).
inline RealMatrix build_orthogonalization_matrix(const RealMatrix& S) {
    return sym_power(S, -0.5);
}

/// @brief Diagonalize Fock in the orthogonal basis (two-step path):
///        diagonalize \(X^\top F X\), then map the eigenvectors back with \(X\).
///
/// Solves \(F C = S C \varepsilon\) whenever \(X\) satisfies \(X^\top S X = I\).
/// \(X\) may be **rectangular**: `CanonicalOrth::X` is n × m with m ≤ n when
/// near-linearly-dependent directions were dropped, and then only m orbitals
/// come back. Eigenvalues are ascending (LAPACK dsyevd via `xt::linalg::eigh`),
/// so the occupied orbitals are the leftmost columns.
/// @param F Fock / Kohn–Sham matrix [Hartree], n × n.
/// @param X Orthogonalization matrix (dimensionless), n × m with m ≤ n
///          (m = n for `build_orthogonalization_matrix`).
/// @return (orbital energies [Hartree], m of them, ascending; coefficients in
///         the original atomic-orbital basis, n × m, dimensionless).
inline std::pair<RealVector, RealMatrix> diagonalize_fock(const RealMatrix& F,
                                                          const RealMatrix& X) {
    if (F.shape(0) != F.shape(1) || F.shape(0) != X.shape(0))
        throw std::invalid_argument(
            "diagonalize_fock: incompatible F and X dimensions");
    const int n = static_cast<int>(X.shape(0));
    const int rank = static_cast<int>(X.shape(1));
    // Reuse the F X buffer for the back-transformed eigenvectors. The
    // canonical basis can have fewer columns than the AO basis.
    RealMatrix C = RealMatrix::from_shape(X.shape());
    RealMatrix F_prime = RealMatrix::from_shape({X.shape(1), X.shape(1)});
    internal::cdiis_product('N', 'N', n, rank, n, F.data(), n, X.data(), n,
                            C.data(), n);
    internal::cdiis_product('T', 'N', rank, rank, n, X.data(), n, C.data(), n,
                            F_prime.data(), rank);
    auto [eig, C_prime] = xt::linalg::eigh(F_prime);
    internal::cdiis_product('N', 'N', n, rank, rank, X.data(), n,
                            C_prime.data(), rank, C.data(), n);
    return {std::move(eig), std::move(C)};
}

/// @brief Natural orbitals of an AO density matrix: \(P S c = n c\).
///
/// The AO density \(P\) is contravariant, so its natural orbitals solve the
/// generalized problem \((S P S)\,c = n\,S c\) — not \(P c = n S c\), which
/// differs by \(S^{-1}\) and selects the wrong occupied space in any
/// non-orthogonal basis. Solved in the orthogonal basis as
/// \(X^\top S P S X\), mapped back with \(X\) (`diagonalize_fock`).
/// @param P Symmetric AO density matrix (dimensionless, occupation folded
///          in), n × n.
/// @param S AO overlap matrix (dimensionless), n × n.
/// @param X Orthogonalization matrix (dimensionless) with \(X^\top S X = I\),
///          n × m, m ≤ n.
/// @return (occupations [dimensionless], m of them, ascending; S-orthonormal
///         natural orbitals in the AO basis, n × m). The most occupied
///         orbitals are the rightmost columns.
inline std::pair<RealVector, RealMatrix> natural_orbitals(const RealMatrix& P,
                                                          const RealMatrix& S,
                                                          const RealMatrix& X) {
    return diagonalize_fock(xt::linalg::dot(S, xt::linalg::dot(P, S)), X);
}

/// @brief Reusable LAPACK workspace for F C = S C ε, with SPD overlap.
/// Allocated at construction; solve reuses every application-owned buffer.
class GeneralizedEigenSolver {
  public:
    /// @param n Matrix dimension (positive, within LAPACK integer limits).
    explicit GeneralizedEigenSolver(int n) : n_(n) {
        if (n <= 0
            || 1.0 + 6.0 * n + 2.0 * n * n > std::numeric_limits<int>::max())
            throw std::invalid_argument(
                "GeneralizedEigenSolver: invalid dimension");
        C_.resize({static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
        B_.resize(C_.shape());
        eig_.resize({static_cast<std::size_t>(n)});
        work_.resize(static_cast<std::size_t>(1 + 6 * n + 2 * n * n));
        iwork_.resize(static_cast<std::size_t>(3 + 5 * n));
    }

    /// @brief Solve using retained buffers; throws on invalid input or LAPACK failure.
    /// @param F Symmetric Hamiltonian, n × n; eigenvalues use its energy unit.
    /// @param S Symmetric positive definite overlap, n × n (dimensionless).
    void solve(const RealMatrix& F, const RealMatrix& S) {
        if (F.shape() != C_.shape() || S.shape() != C_.shape())
            throw std::invalid_argument(
                "GeneralizedEigenSolver: matrix shape mismatch");
        for (std::size_t i = 0; i < F.size(); ++i) {
            if (!std::isfinite(F.data()[i]) || !std::isfinite(S.data()[i]))
                throw std::invalid_argument(
                    "GeneralizedEigenSolver: non-finite matrix");
        }
        // RealMatrix owns contiguous column-major storage. Default xtensor
        // iterators traverse rows, striding across columns on both sides.
        std::copy_n(S.data(), S.size(), B_.data());
        if (F.data() != C_.data())
            std::copy_n(F.data(), F.size(), C_.data());
        const int itype = 1;
        const char jobz = 'V', uplo = 'L';
        const int lwork = static_cast<int>(work_.size());
        const int liwork = static_cast<int>(iwork_.size());
        int info = 0;
        // Explicit documented workspace: the bundled LAPACK query is unreliable.
        dsygvd_(&itype, &jobz, &uplo, &n_, C_.data(), &n_, B_.data(), &n_,
                eig_.data(), work_.data(), &lwork, iwork_.data(), &liwork,
                &info);
        if (info != 0)
            throw std::runtime_error(
                "GeneralizedEigenSolver: dsygvd failed, info="
                + std::to_string(info));
        for (double e : eig_)
            if (!std::isfinite(e))
                throw std::runtime_error(
                    "GeneralizedEigenSolver: non-finite eigenvalue");
    }

    /// @brief Ascending orbital energies, valid after a successful solve.
    /// @return Energies in the Hamiltonian's unit.
    const RealVector& eigenvalues() const { return eig_; }
    /// @brief S-orthonormal eigenvectors in columns, after a successful solve.
    /// @return Dimensionless coefficient matrix.
    const RealMatrix& eigenvectors() const { return C_; }

  private:
    int n_;
    RealMatrix C_, B_;
    RealVector eig_;
    std::vector<double> work_;
    std::vector<int> iwork_;
};

/// @brief Solve F C = S C ε using a temporary LAPACK workspace.
/// @param F Symmetric Hamiltonian, n × n (Hartree for SCF callers).
/// @param S Positive definite overlap, n × n (dimensionless).
/// @return Ascending eigenvalues in F's units and column eigenvectors.
/// @throws std::runtime_error on LAPACK failure, including non-SPD overlap.
inline std::pair<RealVector, RealMatrix>
diagonalize_fock_generalized(const RealMatrix& F, const RealMatrix& S) {
    GeneralizedEigenSolver solver(static_cast<int>(F.shape(0)));
    solver.solve(F, S);
    return {solver.eigenvalues(), solver.eigenvectors()};
}

/// @brief Real nonsymmetric eigenproblem A v = λ v (LAPACK dgeev).
///
/// Follows the explicit-workspace / throw-on-info convention of
/// `diagonalize_fock_generalized` above — no LWORK=-1 query (the bundled
/// LAPACK's workspace query is unreliable, same failure mode documented on
/// `dsygvd_`). The eigenvalues of a real matrix are real or come in conjugate
/// pairs, so they are returned split into real (`wr`) and imaginary (`wi`)
/// parts; this backs the non-Hermitian response spectra of TDHF, ADC, and
/// EOM-CCSD (acronyms expanded at the `dgeev_` binding above). Left
/// eigenvectors are never requested (JOBVL='N').
///
/// @param A     Real nonsymmetric matrix, n × n (matrix-dependent units).
///              Read-only — dgeev overwrites its input, so a copy is taken.
/// @param wr    Out: real parts of the n eigenvalues (resized to n).
/// @param wi    Out: imaginary parts of the n eigenvalues (resized to n); a
///              real eigenvalue has wi(j) == 0, a conjugate pair has
///              wi(j) == -wi(j+1).
/// @param vr    Optional out: right eigenvectors as LAPACK wrote them, i.e. the
///              buffer holds a **column-major** n × n matrix (resized to
///              n × n). nullptr requests eigenvalues only (JOBVR='N'). For a
///              real eigenvalue λ_j column j is its eigenvector; for a
///              conjugate pair (j, j+1) columns j and j+1 hold the LAPACK real
///              and imaginary parts (v(j) = vr[:,j] + i·vr[:,j+1],
///              v(j+1) = vr[:,j] - i·vr[:,j+1]).
///              **Indexing trap:** `RealMatrix` is row-major, so element i of
///              eigenvector j is `vr->data()[j * n + i]`, which reads as
///              `(*vr)(j, i)` — the matrix appears transposed under the natural
///              `(row, col)` accessor. No transposition is done here.
/// @param label Diagnostic tag folded into the throw message on dgeev failure.
/// @throws std::runtime_error when dgeev returns info != 0 — no fallback value.
inline void eig_nonsymmetric(const RealMatrix& A, RealVector& wr,
                             RealVector& wi, RealMatrix* vr = nullptr,
                             std::string_view label = "eig_nonsymmetric") {
    const int n = static_cast<int>(A.shape(0));
    RealMatrix a_work = A; // dgeev overwrites its input; keep the caller's A
    wr = xt::zeros<double>({n});
    wi = xt::zeros<double>({n});

    const char jobvl = 'N';
    const char jobvr = (vr != nullptr) ? 'V' : 'N';
    const int lda = n;
    const int ldvl = 1; // VL unreferenced (JOBVL='N'), LDVL >= 1
    const int ldvr = (vr != nullptr) ? n : 1;
    double vl_unused = 0.0;
    double* vr_ptr = &vl_unused; // dummy target when JOBVR='N'
    if (vr != nullptr) {
        *vr = xt::zeros<double>({n, n}); // column-major, matches dgeev's VR
        vr_ptr = vr->data();
    }

    // Documented dgeev minimum: LWORK >= 4N when eigenvectors are requested,
    // >= 3N otherwise; a fixed margin is added and no LWORK=-1 query is made.
    const int lwork = (vr != nullptr ? 4 : 3) * n + 32;
    std::vector<double> work(static_cast<std::size_t>(lwork));
    int info = 0;

    dgeev_(&jobvl, &jobvr, &n, a_work.data(), &lda, wr.data(), wi.data(),
           &vl_unused, &ldvl, vr_ptr, &ldvr, work.data(), &lwork, &info);
    if (info != 0)
        throw std::runtime_error(std::string(label) + ": dgeev failed, info="
                                 + std::to_string(info));
}

/// @brief Complex Hermitian eigensolve A = V diag(w) V† (LAPACK zheevd).
///
/// Explicit workspace (the bundled LAPACK's LWORK=-1 query is broken — same
/// rationale as `dsygvd_` above). Input is the logical row-major matrix; the
/// wrapper handles the column-major transposition. Shared by the GPW k-point
/// branch and by `herm_function` in `linalg/orbital_tangent.h`.
///
/// @param A Hermitian matrix, n × n (matrix-dependent units: dimensionless for
///          overlap, Hartree for Hamiltonian blocks). Only its Hermitian part
///          is referenced.
/// @param w Out: ascending eigenvalues (n, units of A).
/// @param V Out: n × n eigenvectors, columns = eigenvectors (dimensionless).
/// @throws std::runtime_error on zheevd failure — no fallback.
inline void eigh_hermitian(const CplxMatrix& A, std::vector<double>& w,
                           CplxMatrix& V) {
    const int n = static_cast<int>(A.shape(0));
    // Stage the LOGICAL matrix column-major so LAPACK sees exactly A.
    std::vector<std::complex<double>> buf(static_cast<std::size_t>(n) * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            buf[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * n] =
                A(i, j);
    w.assign(static_cast<std::size_t>(n), 0.0);

    // Documented zheevd minima for JOBZ='V': LWORK >= 2N + N^2,
    // LRWORK >= 1 + 5N + 2N^2, LIWORK >= 3 + 5N (no LWORK=-1 query — broken
    // in the bundled LAPACK, see the dsygvd_ note above).
    const char jobz = 'V';
    const char uplo = 'L';
    const int lwork = 2 * n + n * n + 16;
    const int lrwork = 1 + 5 * n + 2 * n * n + 16;
    const int liwork = 3 + 5 * n + 16;
    std::vector<std::complex<double>> work(static_cast<std::size_t>(lwork));
    std::vector<double> rwork(static_cast<std::size_t>(lrwork));
    std::vector<int> iwork(static_cast<std::size_t>(liwork));
    int info = 0;
    // A and WORK cross as interleaved re/im doubles — see the zheevd_ binding.
    zheevd_(&jobz, &uplo, &n, reinterpret_cast<double*>(buf.data()), &n,
            w.data(), reinterpret_cast<double*>(work.data()), &lwork,
            rwork.data(), &lrwork, iwork.data(), &liwork, &info);
    if (info != 0)
        throw std::runtime_error("linalg::eigh_hermitian: zheevd failed, info="
                                 + std::to_string(info));
    // Columns of the column-major result are the eigenvectors.
    V = xt::zeros<std::complex<double>>({n, n});
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            V(i, j) = buf[static_cast<std::size_t>(i)
                          + static_cast<std::size_t>(j) * n];
}

} // namespace linalg
} // namespace cpu
} // namespace ATV
