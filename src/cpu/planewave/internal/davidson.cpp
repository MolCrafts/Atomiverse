/// @file cpu/planewave/internal/davidson.cpp
/// @brief Iterative block Davidson with FFT-based H·ψ and KB non-local potential.
///
/// Subspace utilities (Y_lm, Jacobi eigensolver, initial subspace) live in
/// internal/pw_subspace.cpp, shared with the CUDA band solver.
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/planewave/internal/pw_subspace.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <fftw3.h>
#include <stdexcept>
#include <vector>

namespace ATV {
namespace cpu {
namespace pw {
namespace internal {

using internal::n_m_for_l;

namespace {

// ── Pad G-sphere vector to full c2c FFT grid ──

void pad_to_fft(const PWWorkspace& ws, const std::complex<AccReal>* psi_g,
                fftw_complex* psi_fft) {
    int nr = ws.nr;
    int nx = ws.fft_nx, ny = ws.fft_ny, nz = ws.fft_nz;
    auto& gv = *ws.gvec;
    for (int i = 0; i < nr; ++i)
        psi_fft[i][0] = psi_fft[i][1] = 0;
    for (int ig = 0; ig < ws.n_g; ++ig) {
        int ix = ((gv.h[ig] % nx) + nx) % nx;
        int iy = ((gv.k[ig] % ny) + ny) % ny;
        int iz = ((gv.l[ig] % nz) + nz) % nz;
        int idx = ix + nx * (iy + ny * iz);
        if (idx >= 0 && idx < nr) {
            psi_fft[idx][0] = static_cast<double>(psi_g[ig].real());
            psi_fft[idx][1] = static_cast<double>(psi_g[ig].imag());
        }
    }
}

// ── Extract from FFT grid back to G-sphere ──

void extract_from_fft(const PWWorkspace& ws, const fftw_complex* psi_fft,
                      std::complex<AccReal>* psi_g) {
    int nx = ws.fft_nx, ny = ws.fft_ny, nz = ws.fft_nz;
    auto& gv = *ws.gvec;
    for (int ig = 0; ig < ws.n_g; ++ig) {
        int ix = ((gv.h[ig] % nx) + nx) % nx;
        int iy = ((gv.k[ig] % ny) + ny) % ny;
        int iz = ((gv.l[ig] % nz) + nz) % nz;
        int idx = ix + nx * (iy + ny * iz);
        psi_g[ig] =
            std::complex<AccReal>(static_cast<AccReal>(psi_fft[idx][0]),
                                  static_cast<AccReal>(psi_fft[idx][1]));
    }
}

// ── Apply Hamiltonian: (Hψ)(G) = T(G)ψ(G) + FFT[V_eff(r)·IFFT[ψ(G)]] + V_NL·ψ ──

void apply_local(const PWWorkspace& ws, const std::complex<AccReal>* psi_g,
                 std::complex<AccReal>* Hpsi_g, fftw_complex* work_buf) {
    int ng = ws.n_g, nr = ws.nr;

    // Step 1: IFFT ψ(G) → ψ(r)  (c2c backward)
    pad_to_fft(ws, psi_g, work_buf);
    ws.fft->c2c_bwd(work_buf); // now work_buf = ψ(r)

    // Step 2: ψ(r) *= V_eff(r)
    for (int i = 0; i < nr; ++i) {
        AccReal V = ws.V_eff_r[i];
        work_buf[i][0] *= V;
        work_buf[i][1] *= V;
    }

    // Step 3: FFT V_eff(r)·ψ(r) → (Vψ)(G)  (c2c forward)
    ws.fft->c2c_fwd(work_buf); // now work_buf = FFT[V_eff·ψ]

    // QE: tgwave_r2g divides by N. FFTW c2c_fwd does not → divide by N.
    // This gives the correct off-diagonal V_eff for density development.
    extract_from_fft(ws, work_buf, Hpsi_g);
    AccReal inv_N = AccReal(1) / AccReal(nr);
    for (int ig = 0; ig < ng; ++ig)
        Hpsi_g[ig] = Hpsi_g[ig] * inv_N + ws.gvec->ekin[ig] * psi_g[ig];
}

void apply_hamiltonian(const PWWorkspace& ws,
                       const std::complex<AccReal>* psi_g,
                       std::complex<AccReal>* Hpsi_g, fftw_complex* work_buf,
                       int columns = 1) {
    const int ng = ws.n_g;
    for (int band = 0; band < columns; ++band)
        apply_local(ws, psi_g + band * ng, Hpsi_g + band * ng, work_buf);

    constexpr int block = 8;
    constexpr double one[] = {1, 0}, zero[] = {0, 0};
    std::array<double, 2 * 5 * block> overlaps;
    for (const auto& atom_proj : ws.kb_proj) {
        for (const auto& projector : atom_proj) {
            const int nm = n_m_for_l(projector.l);
            if (projector.l < 0 || projector.l > 2
                || projector.beta_G.dimension() != 2
                || projector.beta_G.shape()[0] != static_cast<std::size_t>(nm)
                || projector.beta_G.shape()[1] != static_cast<std::size_t>(ng))
                throw std::invalid_argument(
                    "PW Hamiltonian: KB columns must be prepared for the "
                    "current k-sphere");
            const AccReal D = projector.d;
            if (D == AccReal(0))
                continue;
            const auto* beta =
                reinterpret_cast<const double*>(projector.beta_G.data());
            const double scale[] = {D, 0};
            for (int first = 0; first < columns; first += block) {
                const int count = std::min(block, columns - first);
                const auto offset = static_cast<std::size_t>(first) * ng;
                zgemm_("C", "N", &nm, &count, &ng, one, beta, &ng,
                       reinterpret_cast<const double*>(psi_g + offset), &ng,
                       zero, overlaps.data(), &nm);
                zgemm_("N", "N", &ng, &count, &nm, scale, beta, &ng,
                       overlaps.data(), &nm, one,
                       reinterpret_cast<double*>(Hpsi_g + offset), &ng);
            }
        }
    }
}

} // namespace

void pw_apply_h(const PWWorkspace& ws, const std::complex<AccReal>* psi_g,
                std::complex<AccReal>* hpsi_g, fftw_complex* work_buf) {
    apply_hamiltonian(ws, psi_g, hpsi_g, work_buf);
}

void pw_apply_h(const PWWorkspace& ws, const std::complex<AccReal>* psi_g,
                std::complex<AccReal>* hpsi_g) {
    FFTWBuffer<fftw_complex> buf(static_cast<std::size_t>(ws.nr));
    apply_hamiltonian(ws, psi_g, hpsi_g, buf.data());
}

// ── Public interface ──

void DavidsonSolver::prepare(const PWWorkspace& ws) {
    if (ws.nr > 0)
        work_buf_.resize(static_cast<std::size_t>(ws.nr));
}

void DavidsonSolver::step(PWWorkspace& ws,
                          std::vector<std::complex<AccReal>>* seeds) {
    int ng = ws.n_g;
    int nb = n_bands_;
    int nr = ws.nr;

    ws.eigenvalues.resize({static_cast<std::size_t>(nb)});

    // FFT work buffer for H·ψ — pre-allocated in prepare(); guard against
    // direct low-level use that skipped prepare().
    if (work_buf_.size() < static_cast<std::size_t>(nr))
        work_buf_.resize(static_cast<std::size_t>(nr));
    auto* work_buf = work_buf_.data();

    // ── Initialize subspace (atomic wavefunctions or lowest-T(G) PWs) ──
    std::vector<std::complex<AccReal>> sub_vectors;
    int n_sub = internal::init_subspace(*ws.gvec, ws.atom_wfc, ws.atom_pos_bohr,
                                        ws.wfc, nb, sub_vectors, seeds);
    ws.wfc.resize({static_cast<std::size_t>(nb), static_cast<std::size_t>(ng)});
    std::vector<std::complex<AccReal>> H_sub_vectors(n_sub * ng);
    int computed = 0;
    linalg::CplxMatrix projected;

    // ── Davidson iteration ──
    const int max_david = max_iter_;
    const AccReal tolerance2 = tol_ * tol_;

    for (int idavid = 0; idavid < max_david; ++idavid) {
        // Compute H·v_j for new subspace vectors
        const auto offset = static_cast<std::size_t>(computed) * ng;
        apply_hamiltonian(ws, sub_vectors.data() + offset,
                          H_sub_vectors.data() + offset, work_buf,
                          n_sub - computed);

        // Rows hold basis vectors. Hs = V^dagger H V in the physical
        // column-vector convention; only the first factor is conjugated.
        constexpr double one[] = {1, 0}, zero[] = {0, 0};
        const auto* basis = reinterpret_cast<const double*>(sub_vectors.data());
        const auto* applied =
            reinterpret_cast<const double*>(H_sub_vectors.data());
        const auto size = static_cast<std::size_t>(n_sub);
        auto Hs = linalg::CplxMatrix::from_shape({size, size});
        // During one solve neither H nor the old columns change. Only
        // V† H ΔV is new. BLAS writes its columns as rows of the C++ array.
        for (int i = 0; i < computed; ++i)
            std::copy_n(projected.data() + i * computed, computed,
                        Hs.data() + i * n_sub);
        const int added = n_sub - computed;
        zgemm_("C", "N", &n_sub, &added, &ng, one, basis, &ng,
               applied + 2 * offset, &ng, zero,
               reinterpret_cast<double*>(Hs.data() + computed * size), &n_sub);
        for (int j = computed; j < n_sub; ++j) {
            Hs(j, j) = {Hs(j, j).real(), 0};
            for (int i = 0; i < j; ++i) {
                Hs(i, j) = Hs(j, i);
                Hs(j, i) = std::conj(Hs(i, j));
            }
        }
        computed = n_sub;
        projected = std::move(Hs);
        std::vector<double> sub_eig;
        linalg::CplxMatrix sub_vecs;
        linalg::eigh_hermitian(projected, sub_eig, sub_vecs);

        // H is fixed during the subspace solve: H(Vc)=(HV)c. Rotate the
        // retained eigenvectors by ordinary transpose, preserving Bloch phases.
        const auto rotate = [&](const double* vectors, auto* output) {
            zgemm_("N", "T", &ng, &nb, &n_sub, one, vectors, &ng,
                   reinterpret_cast<const double*>(sub_vecs.data()), &n_sub,
                   zero, reinterpret_cast<double*>(output), &ng);
        };
        rotate(basis, ws.wfc.data());

        // Compute residuals and check convergence
        std::vector<std::complex<AccReal>> residuals(nb * ng);
        rotate(applied, residuals.data());
        std::vector<AccReal> residual_norm2(nb, 0);
        for (int b = 0; b < nb; ++b) {
            // R = H·ψ - ε·ψ
            for (int ig = 0; ig < ng; ++ig) {
                auto& R = residuals[b * ng + ig];
                R -= sub_eig[b] * ws.wfc(b, ig);
                residual_norm2[b] += std::norm(R);
            }

            // Store eigenvalue
            ws.eigenvalues[b] = sub_eig[b];
        }
        if (*std::max_element(residual_norm2.begin(), residual_norm2.end())
            <= tolerance2)
            break;

        // Always add residuals to build crystal field (QE approach)

        // Add preconditioned residuals for unconverged bands
        if (idavid < max_david - 1 && n_sub < ng) {
            int n_added = 0;
            constexpr int stride = 1;
            constexpr double minus_one[] = {-1, 0};
            std::vector<double> overlaps(2 * (size + nb));
            for (int b = 0; b < nb && n_sub < ng; ++b) {
                // Converged band: appending its residual would only
                // inject rounding noise into the subspace.
                if (residual_norm2[b] <= tolerance2)
                    continue;

                // Precondition: δ(G) = -R(G) / (T(G) - ε). The clamp keeps
                // the T(G) ≈ ε crossing from amplifying residual noise by
                // orders of magnitude (the preconditioner only needs to be
                // roughly right for Davidson to converge).
                std::vector<std::complex<AccReal>> delta(ng);
                AccReal eps = sub_eig[b];
                for (int ig = 0; ig < ng; ++ig) {
                    AccReal denom = ws.gvec->ekin[ig] - eps;
                    // Damp near-degenerate contributions
                    AccReal damp = std::abs(denom);
                    if (damp < AccReal(1e-2))
                        denom = (denom >= 0 ? AccReal(1e-2) : AccReal(-1e-2));
                    delta[ig] = -residuals[b * ng + ig] / denom;
                }

                // Normalize first so the drop threshold below is
                // scale-free, then orthogonalize with TWO Gram-Schmidt
                // passes ("twice is enough"): a single pass loses
                // orthogonality once the subspace is large, and the
                // standard Rayleigh-Ritz then drifts unboundedly below
                // the true eigenvalues.
                AccReal pre_norm = 0;
                for (int ig = 0; ig < ng; ++ig)
                    pre_norm += std::norm(delta[ig]);
                if (pre_norm == AccReal(0))
                    continue;
                AccReal inv_pre = AccReal(1) / std::sqrt(pre_norm);
                for (int ig = 0; ig < ng; ++ig)
                    delta[ig] *= inv_pre;
                const auto* columns =
                    reinterpret_cast<const double*>(sub_vectors.data());
                auto* correction = reinterpret_cast<double*>(delta.data());
                for (int pass = 0; pass < 2; ++pass) {
                    zgemv_("C", &ng, &n_sub, one, columns, &ng, correction,
                           &stride, zero, overlaps.data(), &stride);
                    zgemv_("N", &ng, &n_sub, minus_one, columns, &ng,
                           overlaps.data(), &stride, one, correction, &stride);
                }

                // Drop only true rounding-level remainders (the 2-pass
                // CGS makes small-but-genuine new directions accurate).
                AccReal delta_norm = 0;
                for (int ig = 0; ig < ng; ++ig)
                    delta_norm += std::norm(delta[ig]);
                if (delta_norm < AccReal(1e-24))
                    continue;
                AccReal inv_norm = AccReal(1) / std::sqrt(delta_norm);
                for (int ig = 0; ig < ng; ++ig)
                    delta[ig] *= inv_norm;

                // Add to subspace — grow the storage BEFORE writing the
                // new column. (The historical PW_Davidson wrote slot
                // n_sub first and resized afterwards: a heap-buffer
                // overflow of one full column per expansion, latent
                // until the allocator layout exposed it.)
                int j = n_sub++;
                sub_vectors.resize(static_cast<std::size_t>(n_sub) * ng);
                H_sub_vectors.resize(static_cast<std::size_t>(n_sub) * ng);
                for (int ig = 0; ig < ng; ++ig)
                    sub_vectors[j * ng + ig] = delta[ig];
                ++n_added;
            }
            if (n_added == 0)
                break; // all bands converged / spanned — done
        }
    }
}

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
