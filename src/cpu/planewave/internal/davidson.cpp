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

// The density grid usually spans twice the wavefunction bandwidth.
// Round the active width up to an even number for FFTW vector batches.
int wave_width(int n) { return std::min(n, 2 * ((n + 3) / 4)); }

int wrap(int i, int n) { return (i % n + n) % n; }

} // namespace

void WaveFFT::prepare(const PWWorkspace& ws, fftw_complex* scratch) {
    const int nx = ws.fft_nx, ny = ws.fft_ny, nz = ws.fft_nz;
    if (nx == nx_ && ny == ny_ && nz == nz_)
        return;
    if (nx <= 0 || ny <= 0 || nz <= 0 || nx * ny * nz != ws.nr)
        throw std::invalid_argument("PW: inconsistent wavefunction FFT grid");
    nx_ = ny_ = nz_ = 0;
    indices_.clear();
    const int plane = nx * ny;
    const int hx = wave_width(nx), ky = wave_width(ny);
    const fftw_iodim y{ny, nx, nx}, z{nz, plane, plane};
    const fftw_iodim rows[] = {{hx, 1, 1}, {nz, plane, plane}};
    const fftw_iodim sticks[] = {{hx, 1, 1}, {ky, nx, nx}};
    for (int sign : {FFTW_FORWARD, FFTW_BACKWARD}) {
        auto& plans = sign == FFTW_FORWARD ? forward_ : backward_;
        plans[0].reset(fftw_plan_many_dft(1, &nx, ny * nz, scratch, nullptr, 1,
                                          nx, scratch, nullptr, 1, nx, sign,
                                          FFTW_MEASURE));
        plans[1].reset(fftw_plan_guru_dft(1, &y, 2, rows, scratch, scratch,
                                          sign, FFTW_MEASURE));
        plans[2].reset(fftw_plan_guru_dft(1, &z, 2, sticks, scratch, scratch,
                                          sign, FFTW_MEASURE));
        if (!plans[0] || !plans[1] || !plans[2])
            throw std::runtime_error("PW: wavefunction FFT planning failed");
    }
    nx_ = nx;
    ny_ = ny;
    nz_ = nz;
}

void WaveFFT::bind(const PWWorkspace& ws) {
    indices_.clear();
    if (ws.fft_nx != nx_ || ws.fft_ny != ny_ || ws.fft_nz != nz_ || !ws.n_g)
        return;
    const auto& g = *ws.gvec;
    const auto [h0, h1] = std::minmax_element(g.h.begin(), g.h.end());
    const auto [k0, k1] = std::minmax_element(g.k.begin(), g.k.end());
    if (*h1 - *h0 >= wave_width(nx_) || *k1 - *k0 >= wave_width(ny_))
        return;
    // Shift both sides of <G|V|G'> by the same reciprocal vector.
    // V depends only on G-G', so the real-space phase cancels exactly.
    indices_.resize(ws.n_g);
    for (int i = 0; i < ws.n_g; ++i)
        indices_[i] = g.h[i] - *h0
                      + nx_ * (g.k[i] - *k0 + ny_ * wrap(g.l[i], nz_));
}

int WaveFFT::index(const PWWorkspace& ws, int i) const {
    if (!indices_.empty())
        return indices_[i];
    const auto& g = *ws.gvec;
    return wrap(g.h[i], ws.fft_nx)
           + ws.fft_nx * (wrap(g.k[i], ws.fft_ny)
                          + ws.fft_ny * wrap(g.l[i], ws.fft_nz));
}

void WaveFFT::inverse(const PWWorkspace& ws, const std::complex<AccReal>* psi,
                      fftw_complex* grid) const {
    std::memset(grid, 0, ws.nr * sizeof(fftw_complex));
    for (int i = 0; i < ws.n_g; ++i) {
        auto& value = grid[index(ws, i)];
        value[0] = psi[i].real();
        value[1] = psi[i].imag();
    }
    // Inverse z and y only on populated sticks and rows. After the
    // potential product, reverse the order to retain just those outputs.
    if (indices_.empty())
        ws.fft->c2c_bwd(grid);
    else
        for (int axis = 2; axis >= 0; --axis)
            fftw_execute_dft(backward_[axis].get(), grid, grid);
}

void WaveFFT::apply_local(const PWWorkspace& ws,
                          const std::complex<AccReal>* psi,
                          std::complex<AccReal>* result,
                          fftw_complex* grid) const {
    const auto& g = *ws.gvec;
    inverse(ws, psi, grid);
    for (int i = 0; i < ws.nr; ++i) {
        grid[i][0] *= ws.V_eff_r[i];
        grid[i][1] *= ws.V_eff_r[i];
    }
    if (indices_.empty())
        ws.fft->c2c_fwd(grid);
    else
        for (const auto& plan : forward_)
            fftw_execute_dft(plan.get(), grid, grid);

    const AccReal inv_n = AccReal(1) / ws.nr;
    for (int i = 0; i < ws.n_g; ++i) {
        const auto& value = grid[index(ws, i)];
        result[i] = std::complex<AccReal>(value[0], value[1]) * inv_n
                    + g.ekin[i] * psi[i];
    }
}

namespace {

using Complex = std::complex<AccReal>;

bool real_bloch(const Complex* v, std::span<const int> partner) {
    // Relative to the column norm so rescaling a KB projector and its
    // coupling cannot turn a complex projector into a real one.
    AccReal error = 0, scale = 0;
    for (std::size_t i = 0; i < partner.size(); ++i) {
        error += std::norm(v[i] - std::conj(v[partner[i]]));
        scale += std::norm(v[i]);
    }
    return error <= 1e-26 * scale;
}

void project_real(Complex* v, std::span<const int> partner) {
    for (std::size_t i = 0; i < partner.size(); ++i) {
        const auto j = static_cast<std::size_t>(partner[i]);
        if (i <= j) {
            v[i] = (v[i] + std::conj(v[j])) * .5;
            v[j] = std::conj(v[i]);
        }
    }
}

} // namespace

std::vector<int> reflected_modes(const PWWorkspace& ws) {
    const auto& g = *ws.gvec;
    const int ng = ws.n_g;
    if (!ng || ws.fft_nx <= 0 || ws.fft_ny <= 0 || ws.fft_nz <= 0
        || ws.nr != ws.fft_nx * ws.fft_ny * ws.fft_nz)
        return {};
    const auto bounds = [](const auto& axis) {
        const auto [lo, hi] = std::minmax_element(axis.begin(), axis.end());
        return *lo + *hi;
    };
    const int h = bounds(g.h), k = bounds(g.k), l = bounds(g.l);
    const auto index = [&](int x, int y, int z) {
        return wrap(x, ws.fft_nx)
               + ws.fft_nx * (wrap(y, ws.fft_ny)
                              + ws.fft_ny * wrap(z, ws.fft_nz));
    };
    std::vector<int> lookup(ws.nr, -1), partner(ng);
    for (int i = 0; i < ng; ++i) {
        auto& slot = lookup[index(g.h[i], g.k[i], g.l[i])];
        if (slot >= 0)
            return {};
        slot = i;
    }
    for (int i = 0; i < ng; ++i) {
        const int j = lookup[index(h - g.h[i], k - g.k[i], l - g.l[i])];
        if (j < 0 || g.h[i] + g.h[j] != h || g.k[i] + g.k[j] != k
            || g.l[i] + g.l[j] != l)
            return {};
        partner[i] = j;
    }
    return partner;
}

namespace {

// Check Cartesian q too. A displaced sphere may share Γ's integer support.
std::vector<int> conjugate_indices(const PWWorkspace& ws) {
    auto partner = reflected_modes(ws);
    if (partner.empty())
        return {};
    const auto& g = *ws.gvec;
    const int ng = ws.n_g;
    for (int i = 0; i < ng; ++i) {
        const int j = partner[i];
        if (std::abs(g.ekin[i] - g.ekin[j]) > 1e-13)
            return {};
        for (int axis = 0; axis < 3; ++axis)
            if (std::abs(g.g[i][axis] + g.g[j][axis] + 2 * g.kvec[axis])
                > 1e-13)
                return {};
    }
    for (const auto& atom : ws.kb_proj)
        for (const auto& p : atom) {
            if (p.beta_G.dimension() != 2 || p.beta_G.shape()[1] != g.g.size())
                return {};
            for (std::size_t m = 0; m < p.beta_G.shape()[0]; ++m)
                if (!real_bloch(p.beta_G.data() + m * ng, partner))
                    return {};
        }
    return partner;
}

void apply_hamiltonian(const PWWorkspace& ws,
                       const std::complex<AccReal>* psi_g,
                       std::complex<AccReal>* Hpsi_g, fftw_complex* work_buf,
                       int columns, const WaveFFT& fft,
                       std::span<const int> partner = {}) {
    const int ng = ws.n_g;
    int band = 0;
    if (!partner.empty()) {
        // The real scalar local operator commutes with Bloch conjugation J.
        // Use the second output as scratch for a+i b, then split y and Jy.
        for (; band + 1 < columns; band += 2) {
            const auto* a = psi_g + band * ng;
            auto* y = Hpsi_g + band * ng;
            auto* packed = y + ng;
            for (int i = 0; i < ng; ++i)
                packed[i] = a[i] + Complex(-a[ng + i].imag(), a[ng + i].real());
            fft.apply_local(ws, packed, y, work_buf);
            for (int i = 0; i < ng; ++i) {
                const int j = partner[i];
                if (i > j)
                    continue;
                const Complex u = (y[i] + std::conj(y[j])) * .5;
                const Complex v = (y[i] - std::conj(y[j])) * Complex(0, -.5);
                y[i] = u;
                y[j] = std::conj(u);
                packed[i] = v;
                packed[j] = std::conj(v);
            }
        }
    }
    for (; band < columns; ++band)
        fft.apply_local(ws, psi_g + band * ng, Hpsi_g + band * ng, work_buf);

    // For J-real columns the imaginary terms cancel in pairs. Interleaved
    // real and imaginary parts already form the 2G-row real matrix.
    const auto gemm = partner.empty() ? zgemm_ : dgemm_;
    const char* adjoint = partner.empty() ? "C" : "T";
    const int rows = partner.empty() ? ng : 2 * ng;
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
                gemm(adjoint, "N", &nm, &count, &rows, one, beta, &rows,
                     reinterpret_cast<const double*>(psi_g + offset), &rows,
                     zero, overlaps.data(), &nm);
                gemm("N", "N", &rows, &count, &nm, scale, beta, &rows,
                     overlaps.data(), &nm, one,
                     reinterpret_cast<double*>(Hpsi_g + offset), &rows);
            }
        }
    }
}

} // namespace

void pw_apply_h(const PWWorkspace& ws, const std::complex<AccReal>* psi_g,
                std::complex<AccReal>* hpsi_g, fftw_complex* work_buf) {
    apply_hamiltonian(ws, psi_g, hpsi_g, work_buf, 1, WaveFFT{});
}

void pw_apply_h(const PWWorkspace& ws, const std::complex<AccReal>* psi_g,
                std::complex<AccReal>* hpsi_g) {
    FFTWBuffer<fftw_complex> buf(static_cast<std::size_t>(ws.nr));
    apply_hamiltonian(ws, psi_g, hpsi_g, buf.data(), 1, WaveFFT{});
}

// ── Public interface ──

void DavidsonSolver::prepare(const PWWorkspace& ws) {
    if (ws.nr > 0) {
        work_buf_.resize(static_cast<std::size_t>(ws.nr));
        wave_fft_.prepare(ws, work_buf_.data());
    }
}

void DavidsonSolver::step(PWWorkspace& ws,
                          std::vector<std::complex<AccReal>>* seeds,
                          bool predict) {
    int ng = ws.n_g;
    int nb = n_bands_;
    int nr = ws.nr;

    ws.eigenvalues.resize({static_cast<std::size_t>(nb)});

    // FFT work buffer for H·ψ — pre-allocated in prepare(); guard against
    // direct low-level use that skipped prepare().
    if (work_buf_.size() < static_cast<std::size_t>(nr))
        work_buf_.resize(static_cast<std::size_t>(nr));
    auto* work_buf = work_buf_.data();
    wave_fft_.bind(ws);

    // ── Initialize subspace (atomic wavefunctions or lowest-T(G) PWs) ──
    std::vector<std::complex<AccReal>> sub_vectors;
    auto partner = conjugate_indices(ws);
    // Only a fixed-geometry SCF predictor may omit the independent pool.
    // Reorthogonalize the retained Ritz block and always recompute H(V).
    int n_sub = 0;
    if (predict && seeds && !seeds->empty() && ws.wfc.dimension() == 2
        && ws.wfc.shape()[0] == static_cast<std::size_t>(nb)
        && ws.wfc.shape()[1] == static_cast<std::size_t>(ng)) {
        sub_vectors.assign(ws.wfc.begin(), ws.wfc.end());
        n_sub = orthonormalize(sub_vectors, ng, 0, nb);
    }
    const bool warm = n_sub > 0 && n_sub == nb;
    if (!warm)
        n_sub = internal::init_subspace(*ws.gvec, ws.atom_wfc, ws.atom_pos_bohr,
                                        ws.wfc, nb, sub_vectors, seeds, partner);
    // Arbitrary complex warm starts and unpaired kinetic seeds stay general.
    for (int b = 0; b < n_sub && !partner.empty(); ++b)
        if (!real_bloch(sub_vectors.data() + b * ng, partner))
            partner.clear();
    if (!partner.empty())
        for (int b = 0; b < n_sub; ++b)
            project_real(sub_vectors.data() + b * ng, partner);
    ws.wfc.resize({static_cast<std::size_t>(nb), static_cast<std::size_t>(ng)});
    std::vector<std::complex<AccReal>> H_sub_vectors(n_sub * ng);
    int computed = 0;
    linalg::CplxMatrix projected;
    linalg::RealMatrix real_projected;
    std::vector<Complex> residuals(static_cast<std::size_t>(nb) * ng);
    std::vector<Complex> delta(ng);

    // ── Davidson iteration ──
    const int max_david = max_iter_;
    const AccReal tolerance2 = tol_ * tol_;

    for (int idavid = 0; idavid < max_david; ++idavid) {
        // Compute H·v_j for new subspace vectors
        const auto offset = static_cast<std::size_t>(computed) * ng;
        apply_hamiltonian(ws, sub_vectors.data() + offset,
                          H_sub_vectors.data() + offset, work_buf,
                          n_sub - computed, wave_fft_, partner);

        // Rows hold basis vectors. Hs = V^dagger H V in the physical
        // column-vector convention; only the first factor is conjugated.
        constexpr double one[] = {1, 0}, zero[] = {0, 0};
        const auto* basis = reinterpret_cast<const double*>(sub_vectors.data());
        const auto* applied =
            reinterpret_cast<const double*>(H_sub_vectors.data());
        const auto size = static_cast<std::size_t>(n_sub);
        const int added = n_sub - computed;
        std::vector<double> sub_eig;
        linalg::CplxMatrix sub_vecs;
        linalg::RealMatrix real_vecs;
        if (partner.empty()) {
            auto Hs = linalg::CplxMatrix::from_shape({size, size});
            // During one solve neither H nor the old columns change. Only
            // V† H ΔV is new. BLAS writes its columns as rows of the C++ array.
            for (int i = 0; i < computed; ++i)
                std::copy_n(projected.data() + i * computed, computed,
                            Hs.data() + i * n_sub);
            zgemm_("C", "N", &n_sub, &added, &ng, one, basis, &ng,
                   applied + 2 * offset, &ng, zero,
                   reinterpret_cast<double*>(Hs.data() + computed * size),
                   &n_sub);
            for (int j = computed; j < n_sub; ++j) {
                Hs(j, j) = {Hs(j, j).real(), 0};
                for (int i = 0; i < j; ++i) {
                    Hs(i, j) = Hs(j, i);
                    Hs(j, i) = std::conj(Hs(i, j));
                }
            }
            projected = std::move(Hs);
            linalg::eigh_hermitian(projected, sub_eig, sub_vecs);
        } else {
            // Keep V†HV real throughout. The real matrix is column-major.
            const int rows = 2 * ng;
            auto symmetric = linalg::RealMatrix::from_shape({size, size});
            for (int j = 0; j < computed; ++j)
                std::copy_n(real_projected.data() + j * computed, computed,
                            symmetric.data() + j * n_sub);
            dgemm_("T", "N", &n_sub, &added, &rows, one, basis, &rows,
                   applied + 2 * offset, &rows, zero,
                   symmetric.data() + computed * size, &n_sub);
            for (int j = computed; j < n_sub; ++j)
                for (int i = 0; i < j; ++i)
                    symmetric(j, i) = symmetric(i, j);
            real_projected = std::move(symmetric);
            auto [values, vectors] = xt::linalg::eigh(real_projected);
            sub_eig.assign(values.begin(), values.end());
            real_vecs = std::move(vectors);
        }
        computed = n_sub;

        // H is fixed during the subspace solve: H(Vc)=(HV)c. Rotate the
        // retained eigenvectors by ordinary transpose, preserving Bloch phases.
        const auto rotate = [&](const double* vectors, auto* output) {
            if (!partner.empty()) {
                const int rows = 2 * ng;
                dgemm_("N", "N", &rows, &nb, &n_sub, one, vectors, &rows,
                       real_vecs.data(), &n_sub, zero,
                       reinterpret_cast<double*>(output), &rows);
                return;
            }
            zgemm_("N", "T", &ng, &nb, &n_sub, one, vectors, &ng,
                   reinterpret_cast<const double*>(sub_vecs.data()), &n_sub,
                   zero, reinterpret_cast<double*>(output), &ng);
        };
        rotate(basis, ws.wfc.data());

        // Compute residuals and check convergence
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
        const auto worst =
            *std::max_element(residual_norm2.begin(), residual_norm2.end());
        if (worst <= tolerance2)
            return;
        // A first residual above 0.01 Ha indicates a poor predictor.
        // Retry with the full seed pool, as for a stalled expansion below.
        if (warm && idavid == 0 && worst > AccReal(1e-4))
            break;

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
                const auto project = [&]() {
                    AccReal pre_norm = 0;
                    for (int ig = 0; ig < ng; ++ig)
                        pre_norm += std::norm(delta[ig]);
                    if (pre_norm == AccReal(0))
                        return AccReal(0);
                    AccReal inv_pre = AccReal(1) / std::sqrt(pre_norm);
                    for (int ig = 0; ig < ng; ++ig)
                        delta[ig] *= inv_pre;
                    const auto* columns =
                        reinterpret_cast<const double*>(sub_vectors.data());
                    auto* correction = reinterpret_cast<double*>(delta.data());
                    const int rows = partner.empty() ? ng : 2 * ng;
                    const auto gemv = partner.empty() ? zgemv_ : dgemv_;
                    const char* adjoint = partner.empty() ? "C" : "T";
                    for (int pass = 0; pass < 2; ++pass) {
                        gemv(adjoint, &rows, &n_sub, one, columns, &rows,
                             correction, &stride, zero, overlaps.data(),
                             &stride);
                        gemv("N", &rows, &n_sub, minus_one, columns, &rows,
                             overlaps.data(), &stride, one, correction, &stride);
                    }

                    // Remove antisymmetric roundoff before normalizing tiny
                    // corrections. This commutes with the two projections off
                    // the J-invariant basis above.
                    project_real(delta.data(), partner);
                    AccReal delta_norm = 0;
                    for (int ig = 0; ig < ng; ++ig)
                        delta_norm += std::norm(delta[ig]);
                    return delta_norm;
                };
                AccReal delta_norm = project();
                if (delta_norm < AccReal(1e-24)) {
                    // For H=T the inverse diagonal sends R straight back to
                    // the Ritz vector. Recover the missing direction from R.
                    std::copy_n(residuals.data() + b * ng, ng, delta.data());
                    delta_norm = project();
                }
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
    if (warm)
        step(ws, seeds, false);
}

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
