/// @file cpu/planewave/internal/davidson.cpp
/// @brief Iterative block Davidson with FFT-based H·ψ and KB non-local potential.
///
/// Subspace utilities (Y_lm, Jacobi eigensolver, initial subspace) live in
/// internal/pw_subspace.cpp, shared with the CUDA band solver.
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/planewave/internal/projector_harmonics.h"
#include "atomiverse/cpu/planewave/internal/pw_subspace.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <fftw3.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdexcept>
#include <vector>

namespace ATV {
namespace cpu {
namespace pw {
namespace internal {

using internal::n_m_for_l;

namespace {

using Complex = std::complex<AccReal>;

/// Squared relative defect ‖v − Cv‖²/‖v‖² below which a column is real in
/// the Bloch sense: 1e-13 relative, a few ulps above double rounding of the
/// projector tables.
constexpr AccReal kRealBlochDefect2 = AccReal(1e-26);
/// Absolute tolerance on |G+k| kinetic energy (Ha) and Cartesian components
/// (1/Bohr) when pairing G with −G−2k: double rounding of the reciprocal
/// lattice, far below any distinct mode spacing.
constexpr AccReal kReflectionTolerance = AccReal(1e-13);
/// A warm first Davidson sweep with a squared residual above this (0.01 Ha
/// residual norm) means the predicted subspace is poor; restart from the
/// full seed pool.
constexpr AccReal kPoorWarmStart2 = AccReal(1e-4);
/// Squared norm below which a projected correction is numerically zero
/// (1e-12 in norm, a few ulps of a unit band); same value as the CUDA
/// solver's acceptance test.
constexpr AccReal kNullCorrection2 = AccReal(1e-24);

bool real_bloch(const Complex* v, std::span<const int> partner) {
    // Relative to the column norm so rescaling a KB projector and its
    // coupling cannot turn a complex projector into a real one.
    AccReal error = 0, scale = 0;
    for (std::size_t i = 0; i < partner.size(); ++i) {
        error += std::norm(v[i] - std::conj(v[partner[i]]));
        scale += std::norm(v[i]);
    }
    return error <= kRealBlochDefect2 * scale;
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

// Check Cartesian q too. A displaced sphere may share Γ's integer support.
std::vector<int> conjugate_indices(const PWWorkspace& ws) {
    auto partner = reflected_modes(ws);
    if (partner.empty())
        return {};
    const auto& g = *ws.gvec;
    const int ng = ws.n_g;
    for (int i = 0; i < ng; ++i) {
        const int j = partner[i];
        if (std::abs(g.ekin[i] - g.ekin[j]) > kReflectionTolerance)
            return {};
        for (int axis = 0; axis < 3; ++axis)
            if (std::abs(g.g[i][axis] + g.g[j][axis] + 2 * g.kvec[axis])
                > kReflectionTolerance)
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

/// FFT workers for the local part of H·V: one nr-point scratch grid each.
/// Small grids, grids whose per-worker slices would lose FFTW's SIMD
/// alignment, and calls from inside a parallel region stay serial.
int fft_workers(int bands, int nr) {
#ifdef _OPENMP
    if (nr >= 2048 && nr % 4 == 0 && !omp_in_parallel())
        return std::max(1, std::min(bands, omp_get_max_threads()));
#endif
    return 1;
}

/// The calling worker's slice of a workers·nr scratch buffer.
fftw_complex* worker_grid(fftw_complex* work_buf, int nr) {
#ifdef _OPENMP
    return work_buf + static_cast<std::size_t>(omp_get_thread_num()) * nr;
#else
    (void)nr;
    return work_buf;
#endif
}

int validate(const KBProjector& p, int ng) {
    if (p.l < 0 || p.l > kMaxProjectorAngular || p.beta_G.dimension() != 2
        || p.beta_G.shape()[0] != static_cast<std::size_t>(n_m_for_l(p.l))
        || p.beta_G.shape()[1] != static_cast<std::size_t>(ng))
        throw std::invalid_argument("PW Hamiltonian: KB columns must be "
                                    "prepared for the current k-sphere");
    return n_m_for_l(p.l);
}

void apply_hamiltonian(const PWWorkspace& ws,
                       const std::complex<AccReal>* psi_g,
                       std::complex<AccReal>* Hpsi_g, fftw_complex* work_buf,
                       int columns, const WaveFFT& fft,
                       std::span<const int> partner = {}, int workers = 1,
                       ProjectorPanel* panel = nullptr) {
    const int ng = ws.n_g, nr = ws.nr;
    // The real scalar local operator commutes with Bloch conjugation J.
    // Use the second output as scratch for a+i b, then split y and Jy.
    const int pairs = partner.empty() ? 0 : columns / 2;
    (void)workers; // only read by the OpenMP clauses
#ifdef _OPENMP
#pragma omp parallel for schedule(static)                                      \
    num_threads(workers) if (workers > 1 && pairs > 1)
#endif
    for (int pair = 0; pair < pairs; ++pair) {
        const int band = 2 * pair;
        const auto* a = psi_g + band * ng;
        auto* y = Hpsi_g + band * ng;
        auto* packed = y + ng;
        for (int i = 0; i < ng; ++i)
            packed[i] = a[i] + Complex(-a[ng + i].imag(), a[ng + i].real());
        fft.apply_local(ws, packed, y, worker_grid(work_buf, nr));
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
    const int singles = columns - 2 * pairs;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)                                      \
    num_threads(workers) if (workers > 1 && singles > 1)
#endif
    for (int single = 0; single < singles; ++single) {
        const int band = 2 * pairs + single;
        fft.apply_local(ws, psi_g + band * ng, Hpsi_g + band * ng,
                        worker_grid(work_buf, nr));
    }

    // For J-real columns the imaginary terms cancel in pairs. Interleaved
    // real and imaginary parts already form the 2G-row real matrix.
    const auto gemm = partner.empty() ? zgemm_ : dgemm_;
    const char* adjoint = partner.empty() ? "C" : "T";
    const int rows = partner.empty() ? ng : 2 * ng;
    constexpr double one[] = {1, 0}, zero[] = {0, 0};
    const auto* psi = reinterpret_cast<const double*>(psi_g);
    auto* hpsi = reinterpret_cast<double*>(Hpsi_g);
    if (panel) {
        const int count = static_cast<int>(panel->coupling.size());
        if (!count)
            return;
        const auto* beta = reinterpret_cast<const double*>(panel->beta.data());
        const int width = partner.empty() ? 2 : 1;
        // The initial seed pool can be wider than the requested bands.
        // Tile it through the same scratch as subsequent expansions.
        const int block =
            static_cast<int>(panel->overlaps.size() / (width * count));
        auto* overlaps = panel->overlaps.data();
        for (int first = 0; first < columns; first += block) {
            const int n = std::min(block, columns - first);
            const auto offset = static_cast<std::size_t>(first) * rows * width;
            gemm(adjoint, "N", &count, &n, &rows, one, beta, &rows,
                 psi + offset, &rows, zero, overlaps, &count);
            for (int b = 0; b < n; ++b)
                for (int m = 0; m < count; ++m)
                    for (int k = 0; k < width; ++k)
                        overlaps[(static_cast<std::size_t>(b) * count + m)
                                     * width
                                 + k] *= panel->coupling[m];
            gemm("N", "N", &rows, &n, &count, one, beta, &rows, overlaps,
                 &count, one, hpsi + offset, &rows);
        }
        return;
    }

    // A standalone Hψ has no subsequent expansion to amortize packing.
    if (columns != 1)
        throw std::logic_error("PW Hamiltonian: missing block projector panel");
    std::array<double, 2 * kMaxProjectorComponents> overlaps;
    for (const auto& atom : ws.kb_proj)
        for (const auto& p : atom) {
            const int nm = validate(p, ng);
            if (p.d == 0)
                continue;
            const auto* beta = reinterpret_cast<const double*>(p.beta_G.data());
            const double scale[] = {p.d, 0};
            gemm(adjoint, "N", &nm, &columns, &rows, one, beta, &rows, psi,
                 &rows, zero, overlaps.data(), &nm);
            gemm("N", "N", &rows, &columns, &nm, scale, beta, &rows,
                 overlaps.data(), &nm, one, hpsi, &rows);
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

void ProjectorPanel::prepare(PWKPointView point, int bands) {
    if (bands <= 0)
        throw std::invalid_argument(
            "PW projector panel needs a positive band count");
    coupling.clear();
    beta.clear();
    const int ng = point.modes.count();
    for (const auto& atom : point.projectors)
        for (const auto& p : atom) {
            const int count = validate(p, ng);
            if (p.d != 0)
                coupling.insert(coupling.end(), count, p.d);
        }
    beta.reserve(coupling.size() * ng);
    for (const auto& atom : point.projectors)
        for (const auto& p : atom)
            if (p.d != 0)
                beta.insert(beta.end(), p.beta_G.begin(), p.beta_G.end());
    overlaps.resize(2 * coupling.size() * bands);
}

void DavidsonSolver::prepare(const PWWorkspace& ws) {
    if (ws.nr > 0) {
        work_buf_.resize(static_cast<std::size_t>(ws.nr)
                         * fft_workers(n_bands_, ws.nr));
        wave_fft_.prepare(ws);
    }
}

void DavidsonSolver::prepare_seeds(const PWWorkspace& ws,
                                   std::vector<Complex>& seeds) {
    seeds.clear();
    if (ws.n_g < n_bands_)
        return; // step diagnoses an insufficient cutoff.
    init_subspace(*ws.gvec, ws.atom_wfc, ws.atom_pos_bohr, {}, n_bands_,
                  sub_vectors_, &seeds, conjugate_indices(ws));
    // A completed reflection pair can straddle the nominal kinetic cutoff.
    // Leave room for the entire pool plus the previous Ritz block, even
    // when orthogonalization will discard some of those columns.
    const auto columns =
        std::max(seeds.size() / ws.n_g + n_bands_,
                 static_cast<std::size_t>(std::min(ws.n_g, 8 * n_bands_)));
    sub_vectors_.reserve(columns * ws.n_g);
}

void DavidsonSolver::step(PWWorkspace& ws,
                          std::vector<std::complex<AccReal>>* seeds,
                          bool predict, ProjectorPanel* panel) {
    int ng = ws.n_g;
    int nb = n_bands_;
    int nr = ws.nr;

    if (ng < nb)
        throw std::invalid_argument(
            "PW: too few plane waves at a k-point for the requested bands, "
            "increase ecut_ry.");

    ws.eigenvalues.resize({static_cast<std::size_t>(nb)});

    // FFT work buffer for H·ψ (one grid per worker) — pre-allocated in
    // prepare(); guard against direct low-level use that skipped prepare().
    const int workers = fft_workers(nb, nr);
    if (work_buf_.size() < static_cast<std::size_t>(nr) * workers)
        work_buf_.resize(static_cast<std::size_t>(nr) * workers);
    auto* work_buf = work_buf_.data();
    wave_fft_.bind(ws);

    // ── Initialize subspace (atomic wavefunctions or lowest-T(G) PWs) ──
    auto& sub_vectors = sub_vectors_;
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
        n_sub =
            internal::init_subspace(*ws.gvec, ws.atom_wfc, ws.atom_pos_bohr,
                                    ws.wfc, nb, sub_vectors, seeds, partner);
    // Arbitrary complex warm starts and unpaired kinetic seeds stay general.
    for (int b = 0; b < n_sub && !partner.empty(); ++b)
        if (!real_bloch(sub_vectors.data() + b * ng, partner))
            partner.clear();
    if (!partner.empty())
        for (int b = 0; b < n_sub; ++b)
            project_real(sub_vectors.data() + b * ng, partner);
    ws.wfc.resize({static_cast<std::size_t>(nb), static_cast<std::size_t>(ng)});
    // Bound the subspace: once another expansion would exceed this many
    // columns, restart from the current Ritz block and its cached images.
    const int capacity = std::min(ng, std::max(n_sub, 8 * nb));
    sub_vectors.reserve(static_cast<std::size_t>(capacity) * ng);
    std::vector<std::complex<AccReal>> H_sub_vectors(n_sub * ng);
    H_sub_vectors.reserve(static_cast<std::size_t>(capacity) * ng);
    int computed = 0;
    linalg::CplxMatrix projected;
    linalg::RealMatrix real_projected;
    std::vector<Complex> residuals(static_cast<std::size_t>(nb) * ng);
    std::vector<Complex> delta(ng);

    // ── Davidson iteration ──
    // Standalone band solves can rebind arbitrary projectors between calls.
    ProjectorPanel local;
    if (!panel) {
        local.prepare(ws.point(), nb);
        panel = &local;
    }
    const int max_david = max_iter_;
    const AccReal tolerance2 = tol_ * tol_;

    for (int idavid = 0; idavid < max_david; ++idavid) {
        // Compute H·v_j for new subspace vectors
        const auto offset = static_cast<std::size_t>(computed) * ng;
        apply_hamiltonian(ws, sub_vectors.data() + offset,
                          H_sub_vectors.data() + offset, work_buf,
                          n_sub - computed, wave_fft_, partner, workers, panel);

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
            if (!std::isfinite(residual_norm2[b]))
                throw std::runtime_error("PW Davidson: nonfinite residual");

            // Store eigenvalue
            ws.eigenvalues[b] = sub_eig[b];
        }
        const auto worst =
            *std::max_element(residual_norm2.begin(), residual_norm2.end());
        if (worst <= tolerance2)
            return;
        // Retry a poor warm start with the full seed pool, as for a stalled
        // expansion below.
        if (warm && idavid == 0 && worst > kPoorWarmStart2)
            break;

        // Capacity restart: replace the basis by the Ritz block. Its images
        // H(Vc) = R + εψ and its projection diag(ε) need no new H·ψ.
        const int unconverged = static_cast<int>(
            std::count_if(residual_norm2.begin(), residual_norm2.end(),
                          [&](AccReal r2) { return r2 > tolerance2; }));
        if (idavid < max_david - 1 && capacity < ng
            && n_sub + unconverged > capacity) {
            sub_vectors.assign(ws.wfc.begin(), ws.wfc.end());
            H_sub_vectors.resize(static_cast<std::size_t>(nb) * ng);
            for (int b = 0; b < nb; ++b)
                for (int ig = 0; ig < ng; ++ig)
                    H_sub_vectors[b * ng + ig] =
                        residuals[b * ng + ig] + sub_eig[b] * ws.wfc(b, ig);
            n_sub = computed = nb;
            const std::array<std::size_t, 2> block{
                static_cast<std::size_t>(nb), static_cast<std::size_t>(nb)};
            if (partner.empty()) {
                projected = xt::zeros<std::complex<AccReal>>(block);
                for (int b = 0; b < nb; ++b)
                    projected(b, b) = sub_eig[b];
            } else {
                real_projected = xt::zeros<double>(block);
                for (int b = 0; b < nb; ++b)
                    real_projected(b, b) = sub_eig[b];
            }
        }

        // Add preconditioned residuals for unconverged bands
        if (idavid < max_david - 1 && n_sub < capacity) {
            int n_added = 0;
            constexpr int stride = 1;
            constexpr double minus_one[] = {-1, 0};
            std::vector<double> overlaps(2 * (size + nb));
            for (int b = 0; b < nb && n_sub < capacity; ++b) {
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
                             overlaps.data(), &stride, one, correction,
                             &stride);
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
                if (delta_norm < kNullCorrection2) {
                    // For H=T the inverse diagonal sends R straight back to
                    // the Ritz vector. Recover the missing direction from R.
                    std::copy_n(residuals.data() + b * ng, ng, delta.data());
                    delta_norm = project();
                }
                if (delta_norm < kNullCorrection2)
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
        step(ws, seeds, false, panel);
}

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
