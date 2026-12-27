/// @file cpu/planewave/internal/davidson.cpp
/// @brief Iterative block Davidson with FFT-based H·ψ and KB non-local potential.
///
/// Subspace utilities (Y_lm, Jacobi eigensolver, initial subspace) live in
/// internal/pw_subspace.cpp, shared with the CUDA band solver.
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/planewave/internal/projector_harmonics.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/internal/pw_subspace.h"
#include "atomiverse/cpu/planewave/qe_units.h"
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

extern "C" {
void dpotrf_(const char*, const int*, double*, const int*, int*);
void dtrsm_(const char*, const char*, const char*, const char*, const int*,
            const int*, const double*, const double*, const int*, double*,
            const int*);
}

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

// A retained real Bloch block is already close to orthonormal. In the
// interleaved real representation X, the imaginary overlaps cancel in
// reflected pairs. Factor XᵀX = LLᵀ and replace X by X L⁻ᵀ in one solve.
bool refresh_ritz_block(Complex* vectors, int bands,
                        std::span<const int> partner,
                        std::vector<double>& gram) {
    if (partner.empty())
        return false;
    const int ng = static_cast<int>(partner.size());
    for (int b = 0; b < bands; ++b)
        if (!real_bloch(vectors + b * ng, partner))
            return false;
    const int rows = 2 * ng;
    auto* x = reinterpret_cast<double*>(vectors);
    gram.resize(static_cast<std::size_t>(bands) * bands);
    linalg::internal::syrk_lower('T', bands, rows, 1, x, rows, 0, gram.data(),
                                 bands);
    // Bound the condition number of the Gram matrix by three. Outside
    // this neighbourhood leave X untouched for rank-revealing projection.
    double defect2 = 0;
    for (int j = 0; j < bands; ++j)
        for (int i = j; i < bands; ++i) {
            const double d = gram[j * bands + i] - (i == j);
            defect2 += (i == j ? 1 : 2) * d * d;
        }
    if (!(defect2 < .25))
        return false;
    int info = 0;
    dpotrf_("L", &bands, gram.data(), &bands, &info);
    if (info != 0)
        return false;
    constexpr double one = 1;
    dtrsm_("R", "L", "T", "N", &rows, &bands, &one, gram.data(), &bands, x,
           &rows);
    return true;
}

} // namespace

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

} // namespace

// The k-sphere and its projectors are fixed throughout a Davidson solve.
// Pack the active beta columns once, in the same order as the couplings.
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

namespace {

void apply_hamiltonian(const PWWorkspace& ws,
                       const std::complex<AccReal>* psi_g,
                       std::complex<AccReal>* Hpsi_g, fftw_complex* work_buf,
                       int columns, const WaveFFT& fft, ProjectorPanel& panel,
                       std::span<const int> partner = {}, int workers = 1) {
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

    // Keep the rank-one path for single-vector callers (Sternheimer CG).
    if (columns == 1 && partner.empty()) {
        for (const auto& atom : ws.kb_proj)
            for (const auto& projector : atom) {
                const auto D = projector.d;
                if (D == 0)
                    continue;
                const int nm = n_m_for_l(projector.l);
                for (int m = 0; m < nm; ++m) {
                    const auto* component = projector.beta_G.data()
                                            + static_cast<std::size_t>(m) * ng;
                    Complex overlap{};
                    for (int i = 0; i < ng; ++i)
                        overlap += std::conj(component[i]) * psi_g[i];
                    overlap *= D;
                    for (int i = 0; i < ng; ++i)
                        Hpsi_g[i] += component[i] * overlap;
                }
            }
        return;
    }

    const int np = static_cast<int>(panel.coupling.size());
    if (!np)
        return;
    // For J-real columns the imaginary terms cancel in pairs. Interleaved
    // real and imaginary parts already form the 2G-row real matrix.
    const auto gemm = partner.empty() ? zgemm_ : dgemm_;
    const char* adjoint = partner.empty() ? "C" : "T";
    const int rows = partner.empty() ? ng : 2 * ng;
    constexpr double one[] = {1, 0}, zero[] = {0, 0};
    const auto* beta = reinterpret_cast<const double*>(panel.beta.data());
    const int width = partner.empty() ? 2 : 1;

    // Each worker owns disjoint output bands for both B†X and B D (B†X).
    // The independent seed pool can exceed the prepacked panel width.
    // Process it in waves so workers never share overlap storage.
    const int capacity = static_cast<int>(panel.overlaps.size() / (width * np));
    constexpr int block = 16;
    for (int start = 0; start < columns; start += capacity) {
        const int end = std::min(columns, start + capacity);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)                                      \
    num_threads(workers) if (workers > 1 && end - start > block)
#endif
        for (int first = start; first < end; first += block) {
            const int count = std::min(block, end - first);
            const auto offset = static_cast<std::size_t>(first) * ng;
            auto* coefficients =
                panel.overlaps.data()
                + static_cast<std::size_t>(first - start) * width * np;
            gemm(adjoint, "N", &np, &count, &rows, one, beta, &rows,
                 reinterpret_cast<const double*>(psi_g + offset), &rows, zero,
                 coefficients, &np);
            for (int b = 0; b < count; ++b)
                for (int i = 0; i < np; ++i)
                    for (int j = 0; j < width; ++j)
                        coefficients[(b * np + i) * width + j] *=
                            panel.coupling[i];
            gemm("N", "N", &rows, &count, &np, one, beta, &rows, coefficients,
                 &np, one, reinterpret_cast<double*>(Hpsi_g + offset), &rows);
        }
    }
}

} // namespace

void pw_apply_h(const PWWorkspace& ws, const std::complex<AccReal>* psi_g,
                std::complex<AccReal>* hpsi_g, fftw_complex* work_buf) {
    ProjectorPanel panel;
    for (const auto& atom : ws.kb_proj)
        for (const auto& projector : atom)
            validate(projector, ws.n_g);
    apply_hamiltonian(ws, psi_g, hpsi_g, work_buf, 1, WaveFFT{}, panel);
}

void pw_apply_h(const PWWorkspace& ws, const std::complex<AccReal>* psi_g,
                std::complex<AccReal>* hpsi_g) {
    FFTWBuffer<fftw_complex> buf(static_cast<std::size_t>(ws.nr));
    pw_apply_h(ws, psi_g, hpsi_g, buf.data());
}

// ── Public interface ──

void DavidsonSolver::prepare(const PWWorkspace& ws, const PWKMesh* mesh) {
    const auto reserve_point = [&](PWKPointView point) {
        const std::size_t ng = point.modes.count();
        std::size_t projectors = 0, atomic = 0;
        for (const auto& atom : point.projectors)
            for (const auto& p : atom)
                if (p.d != 0)
                    projectors += n_m_for_l(p.l);
        for (const auto& atom : point.orbitals)
            for (const auto& orbital : atom)
                atomic += 2 * orbital.l + 1;

        // Reflection can double the four-band kinetic pool. A warm
        // start appends one Ritz block before rank compaction.
        const std::size_t nb = n_bands_;
        const auto seeds = atomic >= nb ? atomic : std::min(ng, 8 * nb);
        const auto columns = seeds + nb;
        const auto capacity = std::max(columns, std::min(ng, 8 * nb));
        basis_.reserve(capacity * ng);
        applied_.reserve(capacity * ng);
        residuals_.reserve(nb * ng);
        panel_.coupling.reserve(projectors);
        panel_.beta.reserve(projectors * ng);
        // B†X and Q†X never coexist. Recursive Q†X panels have
        // rank + width <= capacity, hence at most capacity²/4 entries.
        panel_.overlaps.reserve(
            2 * std::max(projectors * columns, capacity * capacity / 4));
    };
    if (mesh) {
        for (std::size_t i = 0; i < mesh->gv_k.size(); ++i)
            reserve_point(mesh->point(i));
    } else if (ws.gvec) {
        reserve_point(ws.point());
    }
    bands_.reserve(n_bands_);
    dropped_.reserve(n_bands_);
    residual_norm2_.reserve(n_bands_);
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
    init_subspace(*ws.gvec, ws.atom_wfc, ws.atom_pos_bohr, {}, n_bands_, basis_,
                  &seeds, conjugate_indices(ws), &panel_.overlaps);
}

void DavidsonSolver::step(PWWorkspace& ws,
                          std::vector<std::complex<AccReal>>* seeds,
                          bool predict, ProjectorPanel* panel,
                          bool converge_trial) {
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
    auto& sub_vectors = basis_;
    sub_vectors.clear();
    auto partner = conjugate_indices(ws);
    // Only a fixed-geometry SCF predictor may omit the independent pool.
    // Reorthogonalize the retained Ritz block and always recompute H(V).
    int n_sub = 0;
    if (predict && seeds && !seeds->empty() && ws.wfc.dimension() == 2
        && ws.wfc.shape()[0] == static_cast<std::size_t>(nb)
        && ws.wfc.shape()[1] == static_cast<std::size_t>(ng)) {
        sub_vectors.assign(ws.wfc.begin(), ws.wfc.end());
        n_sub =
            refresh_ritz_block(sub_vectors.data(), nb, partner, panel_.overlaps)
                ? nb
                : orthonormalize(sub_vectors, ng, 0, nb, panel_.overlaps);
    }
    const bool warm = n_sub > 0 && n_sub == nb;
    if (!warm)
        n_sub = internal::init_subspace(*ws.gvec, ws.atom_wfc, ws.atom_pos_bohr,
                                        ws.wfc, nb, sub_vectors, seeds, partner,
                                        &panel_.overlaps);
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
    int capacity = std::min(ng, std::max(n_sub, 8 * nb));
    sub_vectors.reserve(static_cast<std::size_t>(capacity) * ng);
    auto& H_sub_vectors = applied_;
    H_sub_vectors.resize(static_cast<std::size_t>(n_sub) * ng);
    H_sub_vectors.reserve(sub_vectors.capacity());
    int computed = 0;
    linalg::CplxMatrix projected;
    linalg::RealMatrix real_projected;
    auto& residuals = residuals_;
    residuals.resize(static_cast<std::size_t>(nb) * ng);

    if (!panel)
        panel_.prepare(ws.point(), std::max(n_sub, nb));
    // ── Davidson iteration ──
    const int max_david = max_iter_;
    const AccReal tolerance2 = tol_ * tol_;
    AccReal initial_worst = 0;
    for (int idavid = 0; idavid < max_david; ++idavid) {
        // Compute H·v_j for new subspace vectors
        const auto offset = static_cast<std::size_t>(computed) * ng;
        apply_hamiltonian(ws, sub_vectors.data() + offset,
                          H_sub_vectors.data() + offset, work_buf,
                          n_sub - computed, wave_fft_, panel ? *panel : panel_,
                          partner, workers);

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
        auto& residual_norm2 = residual_norm2_;
        residual_norm2.assign(nb, 0);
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

        // A trial density will change H again. Carry the improved Ritz
        // block forward after two corrections instead of converging empty
        // states of this temporary H. Stagnation and accepting sweeps still
        // use the full solver with independent seeds.
        if (idavid == 0)
            initial_worst = worst;
        if (!converge_trial && warm && idavid == 2 && worst < initial_worst)
            return;

        // Capacity restart: replace the basis by the Ritz block. Its images
        // H(Vc) = R + εψ and its projection diag(ε) need no new H·ψ.
        const int unconverged = static_cast<int>(
            std::count_if(residual_norm2.begin(), residual_norm2.end(),
                          [&](AccReal r2) { return r2 > tolerance2; }));
        // A thin restart can repeatedly discard the nearby roots needed
        // to resolve a cluster. If progress lags the geometric path to tol,
        // retain those directions through the remaining sweeps. The basis remains
        // bounded by the sphere and the original sweep budget.
        const bool needs_restart = idavid < max_david - 1 && capacity < ng
                                   && n_sub + unconverged > capacity;
        if (needs_restart && adaptive_restart_) {
            const AccReal fraction = AccReal(idavid) / (max_david - 1);
            if (worst >= initial_worst
                             * std::pow(tolerance2 / initial_worst, fraction))
                capacity = ng;
        }
        // A thin restart needs no new H·ψ for its retained Ritz block.
        if (needs_restart && capacity < ng) {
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
            auto& bands = bands_;
            bands.clear();
            for (int b = 0;
                 b < nb && n_sub + static_cast<int>(bands.size()) < capacity;
                 ++b)
                if (residual_norm2[b] > tolerance2)
                    bands.push_back(b);
            const int start = n_sub;
            auto& dropped = dropped_;
            dropped.clear();
            // A diagonal H can send the correction back into the Ritz
            // space. Retry just the rejected columns with raw residuals.
            for (bool precondition : {true, false}) {
                const int end = n_sub + static_cast<int>(bands.size());
                sub_vectors.resize(static_cast<std::size_t>(end) * ng);
                for (int j = n_sub; j < end; ++j) {
                    const int b = bands[j - n_sub];
                    auto* delta =
                        sub_vectors.data() + static_cast<std::size_t>(j) * ng;
                    if (precondition) {
                        // QE PW/src/g_psi.f90 with the kinetic diagonal.
                        // The smooth positive denominator stays finite at
                        // T = ε and approaches T - ε for high-energy modes.
                        constexpr AccReal ry = qe_units::rydberg_to_hartree;
                        for (int ig = 0; ig < ng; ++ig) {
                            const AccReal x = ws.gvec->ekin[ig] - sub_eig[b];
                            const AccReal d = x - ry;
                            const AccReal denom =
                                (ry + x + std::sqrt(ry * ry + d * d)) / 2;
                            delta[ig] = -residuals[b * ng + ig] / denom;
                        }
                    } else {
                        std::copy_n(residuals.data() + b * ng, ng, delta);
                    }
                    project_real(delta, partner);
                    AccReal norm2 = 0;
                    for (int i = 0; i < ng; ++i)
                        norm2 += std::norm(delta[i]);
                    if (norm2 > 0) {
                        const AccReal scale = 1 / std::sqrt(norm2);
                        for (int i = 0; i < ng; ++i)
                            delta[i] *= scale;
                    }
                }
                const int first = n_sub;
                n_sub =
                    orthonormalize(sub_vectors, ng, first, end, panel_.overlaps,
                                   !partner.empty(), kNullCorrection2,
                                   precondition ? &dropped : nullptr);
                if (!precondition || dropped.empty())
                    break;
                for (int& j : dropped)
                    j = bands[j - first];
                bands.swap(dropped);
            }
            sub_vectors.resize(static_cast<std::size_t>(n_sub) * ng);
            H_sub_vectors.resize(sub_vectors.size());
            if (n_sub == start)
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
