/// @file cpu/planewave/internal/davidson.cpp
/// @brief Iterative block Davidson with FFT-based H·ψ and KB non-local potential.
///
/// Subspace utilities (Y_lm, initial subspace) live in
/// internal/pw_subspace.cpp, shared with the CUDA band solver.
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/planewave/internal/convergence.h"
#include "atomiverse/cpu/planewave/internal/projector_harmonics.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/internal/pw_subspace.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <fftw3.h>
#include <functional>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ATV::cpu::pw::internal
{

using internal::n_m_for_l;

namespace
{

using Complex = std::complex<AccReal>;

/// Squared relative defect ‖v − Cv‖²/‖v‖² below which a column is real in
/// the Bloch sense: 1e-13 relative, a few ulps above double rounding of the
/// projector tables.
constexpr AccReal kRealBlochDefect2 = static_cast<AccReal>(1e-26);
/// Absolute tolerance on |G+k| kinetic energy (Ha) and Cartesian components
/// (1/Bohr) when pairing G with −G−2k: double rounding of the reciprocal
/// lattice, far below any distinct mode spacing.
constexpr AccReal kReflectionTolerance = static_cast<AccReal>(1e-13);
/// Maximum squared residual of an intermediate warm predictor (0.01 Ha
/// residual norm). Larger defects require the full independent seed pool.
constexpr AccReal kPoorWarmStart2 = static_cast<AccReal>(1e-4);
/// Squared norm below which a projected correction is numerically zero
/// (1e-12 in norm, a few ulps of a unit band); same value as the CUDA
/// solver's acceptance test.
constexpr AccReal kNullCorrection2 = static_cast<AccReal>(1e-24);

// Reflection can double the four-band kinetic pool. A warm start appends
// one Ritz block before rank compaction. Expansion restarts at eight blocks.
std::size_t subspace_capacity(PWKPointView point, std::size_t bands)
{
    std::size_t atomic = 0;
    for (const auto& atom : point.orbitals)
    {
        for (const auto& orbital : atom)
            atomic += n_m_for_l(orbital.l);
    }
    const auto expansion = std::min<std::size_t>(point.modes.count(), 8 * bands);
    const auto seeds = atomic >= bands ? atomic : expansion;
    return std::max(seeds + bands, expansion);
}

bool real_bloch(const Complex* v, std::span<const int> partner)
{
    // Relative to the column norm so rescaling a KB projector and its
    // coupling cannot turn a complex projector into a real one.
    AccReal error = 0;
    AccReal scale = 0;
    for (std::size_t i = 0; i < partner.size(); ++i)
    {
        error += std::norm(v[i] - std::conj(v[partner[i]]));
        scale += std::norm(v[i]);
    }
    return error <= kRealBlochDefect2 * scale;
}

void project_real(Complex* v, std::span<const int> partner)
{
    for (std::size_t i = 0; i < partner.size(); ++i)
    {
        const auto j = static_cast<std::size_t>(partner[i]);
        if (i <= j)
        {
            v[i] = (v[i] + std::conj(v[j])) * .5;
            v[j] = std::conj(v[i]);
        }
    }
}

} // namespace

/// An isometry from Bloch-real columns to the real Euclidean metric:
/// the pair (z, conj(z)) contributes 2 Re(conj(z) w) to an inner product.
/// Store sqrt(2) z once, or just the real coefficient for a fixed point.
/// This halves the leading dimension of all real subspace and projector
/// products. Only the local FFT and the external orbitals need both modes.
Complex ReflectedPair::pack(const Complex* v) const
{
    return i == j ? Complex(v[i].real(), 0) : (v[i] + std::conj(v[j])) * (std::numbers::sqrt2 / 2);
}

void ReflectedPair::expand(Complex z, Complex* v) const
{
    if (i == j)
    {
        v[i] = z.real();
        return;
    }
    v[i] = z * (std::numbers::sqrt2 / 2);
    v[j] = std::conj(v[i]);
}

// Check Cartesian q too. A displaced sphere may share Γ's integer support.
std::vector<int> conjugate_indices(const PWWorkspace& ws)
{
    auto partner = reflected_modes(ws);
    if (partner.empty())
        return {};
    const auto& g = *ws.gvec;
    const int ng = ws.n_g;
    for (int i = 0; i < ng; ++i)
    {
        const int j = partner[i];
        if (std::abs(g.ekin[i] - g.ekin[j]) > kReflectionTolerance)
            return {};
        for (int axis = 0; axis < 3; ++axis)
        {
            if (std::abs(g.g[i][axis] + g.g[j][axis] + 2 * g.kvec[axis]) > kReflectionTolerance)
                return {};
        }
    }
    for (const auto& atom : ws.kb_proj)
    {
        for (const auto& p : atom)
        {
            if (p.beta_G.dimension() != 2 || p.beta_G.shape()[1] != g.g.size())
                return {};
            for (std::size_t m = 0; m < p.beta_G.shape()[0]; ++m)
            {
                if (!real_bloch(p.beta_G.data() + m * ng, partner))
                    return {};
            }
        }
    }
    return partner;
}

namespace
{
/// FFT workers for the local part of H·V: one nr-point scratch grid each. Small
/// grids, grids whose per-worker slices would lose the SIMD alignment, and
/// calls from inside a parallel region stay serial.
int fft_workers(int bands, int nr)
{
#ifdef _OPENMP
    if (nr >= 2048 && nr % 4 == 0 && !omp_in_parallel())
        return std::max(1, std::min(bands, omp_get_max_threads()));
#endif
    return 1;
}

/// The calling worker's slice of a workers·nr scratch buffer.
template <class T>
T* worker_grid(T* work_buf, int nr)
{
#ifdef _OPENMP
    return work_buf + static_cast<std::size_t>(omp_get_thread_num()) * nr;
#else
    (void)nr;
    return work_buf;
#endif
}

int validate(const KBProjector& p, int ng)
{
    if (p.l < 0 || p.l > kMaxProjectorAngular || p.beta_G.dimension() != 2 ||
        p.beta_G.shape()[0] != static_cast<std::size_t>(n_m_for_l(p.l)) ||
        p.beta_G.shape()[1] != static_cast<std::size_t>(ng))
    {
        throw std::invalid_argument("PW Hamiltonian: KB columns must be "
                                    "prepared for the current k-sphere");
    }
    return n_m_for_l(p.l);
}

} // namespace

// The k-sphere and its projectors are fixed throughout a Davidson solve.
// Pack the active beta columns once, in the same order as the couplings.
void ProjectorPanel::prepare(PWKPointView point, int bands, std::span<const PawBlock> onsite)
{
    blocks = onsite;
    if (bands <= 0)
        throw std::invalid_argument("PW projector panel needs a positive band count");
    coupling.clear();
    beta.clear();
    const int ng = point.modes.count();
    for (const auto& atom : point.projectors)
    {
        for (const auto& p : atom)
        {
            const int count = validate(p, ng);
            if (!blocks.empty() || p.d != 0)
                coupling.insert(coupling.end(), count, p.d);
        }
    }
    beta.reserve(coupling.size() * ng);
    for (const auto& atom : point.projectors)
    {
        for (const auto& p : atom)
        {
            if (!blocks.empty() || p.d != 0)
                beta.insert(beta.end(), p.beta_G.begin(), p.beta_G.end());
        }
    }
    if (blocks.empty())
    {
        overlaps.resize(2 * coupling.size() * bands);
    }
    else
    {
        std::size_t total = 0;
        for (const auto& block : blocks)
            total += block.size;
        if (total != coupling.size())
            throw std::invalid_argument("PAW projector count mismatch");
        const auto capacity = subspace_capacity(point, bands);
        // Both the initial projection and the correction panels use B†X.
        // Recursive Q†X has rank + width <= capacity, in complex storage.
        overlaps.reserve(2 * (capacity * capacity / 4));
        weighted.reserve(total * capacity);
        ritz.resize(total * bands);
        coefficients.reserve(total * capacity);
    }
}

namespace
{

/// Add V_nl ψ of one vector, projector by projector.
void add_projectors_one(const PWWorkspace& ws, const Complex* psi_g, Complex* Hpsi_g)
{
    const int ng = ws.n_g;
    for (const auto& atom : ws.kb_proj)
    {
        for (const auto& projector : atom)
        {
            const auto D = projector.d;
            if (D == 0)
                continue;
            const int nm = n_m_for_l(projector.l);
            for (int m = 0; m < nm; ++m)
            {
                const auto* component = projector.beta_G.data() + static_cast<std::size_t>(m) * ng;
                Complex overlap{};
                for (int i = 0; i < ng; ++i)
                    overlap += std::conj(component[i]) * psi_g[i];
                overlap *= D;
                for (int i = 0; i < ng; ++i)
                    Hpsi_g[i] += component[i] * overlap;
            }
        }
    }
}

/// Add V_nl ψ of a block of vectors with the packed projectors.
/// @param real Every vector and projector is real in the Bloch sense.
void add_projectors(const Complex* psi_g, Complex* Hpsi_g, int ng, int columns, ProjectorPanel& panel, bool real,
                    const Complex* projectors)
{
    const int np = static_cast<int>(panel.coupling.size());
    if (!np)
        return;
    // Interleaved components of the normalized half sphere form real rows.
    const auto gemm = real ? dgemm_ : zgemm_;
    const char* adjoint = real ? "T" : "C";
    const int rows = real ? 2 * ng : ng;
    constexpr double one[] = {1, 0};
    constexpr double zero[] = {0, 0};
    const auto* beta = reinterpret_cast<const double*>(projectors);
    const int width = real ? 1 : 2;

    // Give BLAS the full panel so it can reuse packed beta across bands
    // without competing OpenMP teams. The seed pool may span several panels.
    const int capacity = static_cast<int>(panel.overlaps.size() / (static_cast<std::size_t>(width) * np));
    auto* coefficients = panel.overlaps.data();
    for (int first = 0; first < columns; first += capacity)
    {
        const int count = std::min(capacity, columns - first);
        const auto offset = static_cast<std::size_t>(first) * ng;
        gemm(adjoint, "N", &np, &count, &rows, one, beta, &rows, reinterpret_cast<const double*>(psi_g + offset), &rows,
             zero, coefficients, &np);
        for (int b = 0; b < count; ++b)
        {
            for (int i = 0; i < np; ++i)
            {
                for (int j = 0; j < width; ++j)
                    coefficients[(b * np + i) * width + j] *= panel.coupling[i];
            }
        }
        gemm("N", "N", &rows, &count, &np, one, beta, &rows, coefficients, &np, one,
             reinterpret_cast<double*>(Hpsi_g + offset), &rows);
    }
}

void apply_packed_hamiltonian(const PWWorkspace& ws, const Complex* psi_g, Complex* Hpsi_g, fftw_complex* work_buf,
                              int columns, const WaveFFT& fft, ProjectorPanel& panel,
                              std::span<const ReflectedPair> pairs, int workers, Complex* scratch,
                              const Complex* packed_beta)
{
    const int ng = ws.n_g;
    const int nr = ws.nr;
    (void)workers; // only read by the OpenMP clauses
    // H commutes with Bloch conjugation J. Transform two real bands as
    // a+i b and recover their images from (y+Jy)/2 and (y-Jy)/(2i).
    // The previous Ritz block is dead until the next rotation and has
    // room for one full column per worker.
    const int width = static_cast<int>(pairs.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1 && columns > 2)
#endif
    for (int b = 0; b < columns; b += 2)
    {
        const auto offset = static_cast<std::ptrdiff_t>(b) * width;
        const auto* a = psi_g + offset;
        auto* y = worker_grid(scratch, ng);
        const bool second = b + 1 < columns;
        for (int k = 0; k < width; ++k)
        {
            const auto [i, j] = pairs[k];
            const auto z = second ? a[width + k] : Complex{};
            const Complex iz(-z.imag(), z.real());
            const double scale = i == j ? 1. : std::numbers::sqrt2 / 2;
            y[i] = (a[k] + iz) * scale;
            y[j] = std::conj(a[k] - iz) * scale;
        }
        fft.apply_local(ws, y, y, worker_grid(work_buf, nr));
        auto* out = Hpsi_g + offset;
        for (int k = 0; k < width; ++k)
        {
            out[k] = pairs[k].pack(y);
            if (second)
            {
                const auto [i, j] = pairs[k];
                out[width + k] =
                    i == j ? Complex(y[i].imag(), 0) : (y[i] - std::conj(y[j])) * Complex(0, -std::numbers::sqrt2 / 2);
            }
        }
    }
    add_projectors(psi_g, Hpsi_g, width, columns, panel, true, packed_beta);
}

} // namespace

void apply_hamiltonian(const PWWorkspace& ws, const std::complex<AccReal>* psi_g, std::complex<AccReal>* Hpsi_g,
                       fftw_complex* work_buf, int columns, const WaveFFT& fft, ProjectorPanel& panel,
                       std::span<const int> partner, int workers, int first)
{
    const int ng = ws.n_g;
    const int nr = ws.nr;
    // The real scalar local operator commutes with Bloch conjugation J.
    // Use the second output as scratch for a+i b, then split y and Jy.
    const int pairs = partner.empty() ? 0 : columns / 2;
    (void)workers; // only read by the OpenMP clauses
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1 && pairs > 1)
#endif
    for (int pair = 0; pair < pairs; ++pair)
    {
        const int band = 2 * pair;
        const auto* a = psi_g + static_cast<std::ptrdiff_t>(band) * ng;
        auto* y = Hpsi_g + static_cast<std::ptrdiff_t>(band) * ng;
        auto* packed = y + ng;
        for (int i = 0; i < ng; ++i)
            packed[i] = a[i] + Complex(-a[ng + i].imag(), a[ng + i].real());
        fft.apply_local(ws, packed, y, worker_grid(work_buf, nr));
        for (int i = 0; i < ng; ++i)
        {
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
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1 && singles > 1)
#endif
    for (int single = 0; single < singles; ++single)
    {
        const std::ptrdiff_t band = 2 * pairs + single;
        fft.apply_local(ws, psi_g + band * ng, Hpsi_g + band * ng, worker_grid(work_buf, nr));
    }

    if (!panel.blocks.empty())
    {
        panel.add(Hpsi_g, ng, first, columns, false);
        return;
    }
    // Keep the rank-one path for single-vector callers (Sternheimer CG).
    if (columns == 1 && partner.empty())
    {
        add_projectors_one(ws, psi_g, Hpsi_g);
        return;
    }

    add_projectors(psi_g, Hpsi_g, ng, columns, panel, !partner.empty(), panel.beta.data());
}

void pw_apply_h(const PWWorkspace& ws, const std::complex<AccReal>* psi_g, std::complex<AccReal>* hpsi_g,
                fftw_complex* work_buf, int columns)
{
    ProjectorPanel panel;
    if (columns == 1)
    {
        for (const auto& atom : ws.kb_proj)
        {
            for (const auto& projector : atom)
                validate(projector, ws.n_g);
        }
    }
    else
    {
        panel.prepare(ws.point(), columns);
    }
    apply_hamiltonian(ws, psi_g, hpsi_g, work_buf, columns, WaveFFT{}, panel);
}

void pw_apply_h(const PWWorkspace& ws, const std::complex<AccReal>* psi_g, std::complex<AccReal>* hpsi_g)
{
    device::FftBuffer<fftw_complex> buf(static_cast<std::size_t>(ws.nr));
    pw_apply_h(ws, psi_g, hpsi_g, buf.data());
}

// ── Public interface ──

void DavidsonSolver::prepare(const PWWorkspace& ws, const PWKMesh* mesh, bool paw)
{
    const auto reserve_point = [&](PWKPointView point) {
        const std::size_t ng = point.modes.count();
        std::size_t projectors = 0;
        for (const auto& atom : point.projectors)
        {
            for (const auto& p : atom)
            {
                if (p.d != 0)
                    projectors += n_m_for_l(p.l);
            }
        }
        const std::size_t nb = n_bands_;
        const auto capacity = subspace_capacity(point, nb);
        pairs_.reserve((ng + 1) / 2);
        kinetic_.reserve((ng + 1) / 2);
        if (paw)
        {
            metric_.reserve(capacity * ng);
            ritz_metric_.reserve(nb * ng);
        }
        basis_.reserve(capacity * ng);
        applied_.reserve(capacity * ng);
        // Up to half a block of scratch for a thick restart.
        residuals_.reserve((nb + nb / 2) * ng);
        panel_.coupling.reserve(projectors);
        panel_.beta.reserve(projectors * ng);
        // B†X and Q†X never coexist. Recursive Q†X panels have
        // rank + width <= capacity, hence at most capacity²/4 entries.
        panel_.overlaps.reserve(2 * std::max(projectors * capacity, capacity * capacity / 4));
    };
    if (mesh)
    {
        for (std::size_t i = 0; i < mesh->gv_k.size(); ++i)
            reserve_point(mesh->point(i));
    }
    else if (ws.gvec)
    {
        reserve_point(ws.point());
    }
    bands_.reserve(n_bands_);
    dropped_.reserve(n_bands_);
    residual_norm2_.reserve(n_bands_);
    if (ws.nr > 0)
    {
        work_buf_.resize(static_cast<std::size_t>(ws.nr) * fft_workers(n_bands_, ws.nr));
        // A measured plan costs about 0.3 s for both signs and saves
        // roughly 2 ns per grid point on repeated strided passes. Budget
        // 30 transforms per band over the SCF (including paired columns).
        // Use the total panel work so short solves avoid that setup cost.
        constexpr std::size_t kMeasurePoints = 5'000'000;
        const auto points = static_cast<std::size_t>(ws.nr) * n_bands_;
        using Planning = PrunedFFT3D::Planning;
        wave_fft_.prepare(ws, points >= kMeasurePoints ? Planning::measure : Planning::estimate);
    }
}

void DavidsonSolver::prepare_seeds(const PWWorkspace& ws, std::vector<Complex>& seeds)
{
    seeds.clear();
    if (ws.n_g < n_bands_)
        return; // step diagnoses an insufficient cutoff.
    init_subspace(*ws.gvec, ws.atom_wfc, ws.atom_pos_bohr, {}, n_bands_, basis_, &seeds, conjugate_indices(ws),
                  &panel_.overlaps);
}

namespace
{

/// Projection V†HV of a growing orthonormal basis V of rows, and its
/// eigenvectors. With Bloch-real rows the matrix stays real throughout.
class SubspaceHamiltonian
{
  public:
    SubspaceHamiltonian(int ng, bool real) : ng_(ng), real_(real) {}

    /// Basis columns projected so far.
    [[nodiscard]] int size() const { return size_; }
    /// Ascending eigenvalues of the last `extend`.
    [[nodiscard]] const std::vector<double>& eigenvalues() const { return eigenvalues_; }

    /// Project the basis rows from `size()` up to @p size and diagonalize.
    /// During one solve neither H nor the old rows change: only V†HΔV is new.
    void extend(const std::vector<Complex>& basis, const std::vector<Complex>& applied, int size)
    {
        const auto n = static_cast<std::size_t>(size);
        const auto offset = static_cast<std::size_t>(size_) * ng_;
        const int added = size - size_;
        const auto* v = reinterpret_cast<const double*>(basis.data());
        const auto* hv = reinterpret_cast<const double*>(applied.data() + offset);
        if (real_)
        {
            auto next = enlarge_(real_projected_, n);
            const int rows = 2 * ng_;
            dgemm_("T", "N", &size, &added, &rows, one, v, &rows, hv, &rows, zero, next.data() + size_ * n, &size);
            // BLAS writes its columns as rows of the C++ array.
            for (int j = size_; j < size; ++j)
            {
                for (int i = 0; i < j; ++i)
                    next(j, i) = next(i, j);
            }
            real_projected_ = std::move(next);
            auto [values, vectors] = xt::linalg::eigh(real_projected_);
            eigenvalues_.assign(values.begin(), values.end());
            real_vectors_ = std::move(vectors);
        }
        else
        {
            auto next = enlarge_(projected_, n);
            zgemm_("C", "N", &size, &added, &ng_, one, v, &ng_, hv, &ng_, zero,
                   reinterpret_cast<double*>(next.data() + size_ * n), &size);
            // Rows hold basis vectors and only the first factor is conjugated:
            // the physical column convention.
            for (int j = size_; j < size; ++j)
            {
                next(j, j) = {next(j, j).real(), 0};
                for (int i = 0; i < j; ++i)
                {
                    next(i, j) = next(j, i);
                    next(j, i) = std::conj(next(i, j));
                }
            }
            projected_ = std::move(next);
            linalg::eigh_hermitian(projected_, eigenvalues_, vectors_);
        }
        size_ = size;
    }

    /// Combine rows with @p count eigenvectors c starting at @p first. H is fixed during
    /// the solve, so H(Vc) = (HV)c. The ordinary transpose keeps Bloch phases.
    void rotate(const std::vector<Complex>& rows_in, int count, Complex* output, int first = 0, int width = 0) const
    {
        if (count == 0)
        {
            return;
        }
        const int stride = width ? width : ng_;
        const auto* in = reinterpret_cast<const double*>(rows_in.data());
        auto* out = reinterpret_cast<double*>(output);
        if (real_)
        {
            const int rows = 2 * stride;
            dgemm_("N", "N", &rows, &count, &size_, one, in, &rows,
                   real_vectors_.data() + static_cast<std::size_t>(first) * size_, &size_, zero, out, &rows);
            return;
        }
        zgemm_("N", "T", &stride, &count, &size_, one, in, &stride,
               reinterpret_cast<const double*>(vectors_.data() + first), &size_, zero, out, &stride);
    }

    /// Inactive low roots may defer rotation only when the next
    /// expansion cannot require a compressed or restarted basis.
    [[nodiscard]] int deferred_prefix(std::span<const AccReal> norms2, AccReal tolerance2, int capacity,
                                      int sphere) const
    {
        const int bands = static_cast<int>(norms2.size());
        if (capacity < sphere && (can_compress(bands) || size_ + bands > capacity))
            return 0;
        const auto active = std::ranges::find_if(norms2, [&](AccReal r2) { return r2 >= tolerance2; });
        return static_cast<int>(active - norms2.begin());
    }

    /// Once most roots have converged, even a narrow correction would
    /// cost a cubic diagonalization and two full Ritz rotations. Compress
    /// again only after the active count halves and the retained space
    /// has doubled. This amortizes the rotation and keeps directions for
    /// clustered roots. Retain one adjacent Ritz vector per active root
    /// so the retained block and the next corrections fit in
    /// two band blocks. Rotate both V and HV before replacing the prefix.
    int retain_neighbors(int bands, int active, bool on_track, std::vector<Complex>& basis,
                         std::vector<Complex>& applied, std::vector<Complex>& residuals)
    {
        if (!can_compress(bands) || active > restart_width_.value_or(bands) / 2)
            return 0;
        // On track, limit the independent solve to a quarter block of
        // extra rotations. Keep the entire cluster when progress lags.
        const int extra = on_track ? std::min(active, std::max(1, bands / 4)) : active;
        const auto block = residuals.size();
        const auto count = static_cast<std::size_t>(extra) * ng_;
        residuals.resize(block + count);
        auto* scratch = residuals.data() + block;
        for (auto* rows : {&basis, &applied})
        {
            rotate(*rows, extra, scratch, bands);
            std::copy_n(scratch, count, rows->data() + block);
        }
        residuals.resize(block);
        restart_width_ = active;
        return extra;
    }

    /// Continue from the lowest @p bands Ritz vectors as the basis: the
    /// projection is diag(ε).
    void restart(int bands)
    {
        const std::array<std::size_t, 2> block{static_cast<std::size_t>(bands), static_cast<std::size_t>(bands)};
        if (real_)
        {
            real_projected_ = xt::zeros<double>(block);
            for (int b = 0; b < bands; ++b)
                real_projected_(b, b) = eigenvalues_[b];
        }
        else
        {
            projected_ = xt::zeros<Complex>(block);
            for (int b = 0; b < bands; ++b)
                projected_(b, b) = eigenvalues_[b];
        }
        size_ = bands;
    }

  private:
    [[nodiscard]] bool can_compress(int bands) const { return size_ > 2 * (bands + restart_width_.value_or(0)); }

    static constexpr double one[] = {1, 0};
    static constexpr double zero[] = {0, 0};

    /// Copy of @p old in the leading block of an n × n matrix, the rest unset.
    template <class Matrix>
    [[nodiscard]] Matrix enlarge_(const Matrix& old, std::size_t n) const
    {
        auto out = Matrix::from_shape({n, n});
        for (std::ptrdiff_t i = 0; i < size_; ++i)
            std::copy_n(old.data() + i * size_, size_, out.data() + i * static_cast<std::ptrdiff_t>(n));
        return out;
    }

    int ng_;
    bool real_;
    std::optional<int> restart_width_;
    int size_ = 0;
    linalg::CplxMatrix projected_, vectors_;
    linalg::RealMatrix real_projected_, real_vectors_;
    std::vector<double> eigenvalues_;
};

/// δ = −R/D with a preconditioner on the kinetic diagonal. The smooth positive
/// denominator stays finite at T = ε and approaches T − ε for high-energy modes.
void precondition(std::span<const AccReal> kinetic, const Complex* residual, AccReal eigenvalue, Complex* delta,
                  AccReal shift = rounded_units::rydberg_to_hartree)
{
    for (std::size_t ig = 0; ig < kinetic.size(); ++ig)
    {
        const AccReal x = kinetic[ig] - eigenvalue;
        const AccReal d = x - shift;
        const AccReal denom = (shift + x + std::sqrt(shift * shift + d * d)) / 2;
        delta[ig] = -residual[ig] / denom;
    }
}

// The density matrix is Ψ F Ψ†. With the last filling F held fixed,
// ||(HΨ − ΨΛ) F||²_F = Σ f_b² ||r_b||² measures the residual of the
// columns contributing to the next density, even for signed occupations.
// A fixed filling (or an entirely empty channel) keeps the block norm.
bool trial_improved(std::span<const AccReal> norms2, std::span<const AccReal> occupations,
                    std::optional<AccReal>& initial_block2)
{
    if (!occupations.empty() && occupations.size() != norms2.size())
    {
        throw std::invalid_argument("PW Davidson: expected one trial occupation per band");
    }
    const bool uniform = std::ranges::all_of(occupations, [](AccReal f) { return f == 0; });
    const auto block2 = uniform ? std::accumulate(norms2.begin(), norms2.end(), AccReal{})
                                : std::inner_product(norms2.begin(), norms2.end(), occupations.begin(), AccReal{},
                                                     std::plus<>{}, [](AccReal r2, AccReal f) { return r2 * f * f; });
    if (!initial_block2)
    {
        initial_block2 = block2;
        return false;
    }
    return block2 < *initial_block2;
}

// Only a provisional density may use a partially refined block. Fixed
// shells use the worst residual after two corrections. For smearing,
// previous occupations allow a density-weighted test, while the first
// independent trial has only uniform weights. Full solves never predict.
class TrialProgress
{
    using Refinement = DavidsonSolver::TrialRefinement;

  public:
    enum class Action
    {
        expand,
        keep,
        update,
        reseed
    };

    TrialProgress(Refinement refinement, bool warm, bool first_density, std::span<const AccReal> occupations,
                  const TrialImage* image)
        : refinement_(refinement), warm_(warm), first_density_(first_density && image == nullptr),
          occupations_(occupations), track_block_(warm && image != nullptr && refinement == Refinement::warm_only)
    {
    }

    [[nodiscard]] bool needs_all(int sweep) const
    {
        return refinement_ == Refinement::include_seeds ||
               (!track_block_ && refinement_ != Refinement::full && sweep <= 2);
    }

    [[nodiscard]] AccReal correction_share(int bands) const { return target2_ / bands; }

    [[nodiscard]] bool can_keep(std::span<const AccReal> norms2) const
    {
        return track_block_ && std::accumulate(norms2.begin(), norms2.end(), AccReal{}) < target2_;
    }

    Action assess(int sweep, AccReal worst, std::span<const AccReal> norms2, bool last)
    {
        if (sweep == 0)
            initial_worst_ = worst;
        if (track_block_)
        {
            // Keep Hψ paired with the Ritz vectors. A density-only update
            // would invalidate the image before measuring any improvement.
            // Include empty bands since the next filling can change.
            if (sweep == 0)
            {
                target2_ = std::accumulate(norms2.begin(), norms2.end(), AccReal{}) / 2;
                return worst > kPoorWarmStart2 ? Action::reseed : Action::expand;
            }
            return can_keep(norms2) ? Action::keep : Action::expand;
        }
        if (refinement_ == Refinement::warm_only && (first_density_ || (warm_ && !occupations_.empty())))
        {
            if (sweep > 2)
                return Action::expand;
            const bool improved = trial_improved(norms2, occupations_, initial_block2_);
            const bool refine = !occupations_.empty() && !last;
            if (improved || (refine && sweep == 0 && worst <= kPoorWarmStart2))
                return refine ? Action::update : Action::keep;
            if (warm_ && sweep == 2 && initial_worst_ > kPoorWarmStart2)
                return Action::reseed;
            return Action::expand;
        }
        const bool fixed = refinement_ == Refinement::fixed_warm || refinement_ == Refinement::include_seeds;
        if (warm_ && sweep == (fixed ? 2 : 0) && worst > kPoorWarmStart2)
            return Action::reseed;
        const bool can_predict =
            warm_ ? refinement_ != Refinement::full && sweep == 2
                  : refinement_ == Refinement::include_seeds && sweep >= 2 && worst <= kPoorWarmStart2;
        return can_predict && worst < initial_worst_ ? Action::keep : Action::expand;
    }

    [[nodiscard]] AccReal initial_worst() const { return initial_worst_; }

  private:
    Refinement refinement_;
    bool warm_, first_density_;
    std::span<const AccReal> occupations_;
    bool track_block_;
    AccReal target2_ = 0;
    AccReal initial_worst_ = 0;
    std::optional<AccReal> initial_block2_;
};

// A retained Ritz block Q is usually orthonormal to rounding error.
// Check ||QᵀQ - I||_F on the packed real columns in one symmetric
// rank-k product, instead of projecting each panel against its prefix.
// Allow 32 ulps per unit column in RMS. Larger defects still go through QR.
bool prepare_trial(std::vector<Complex>& basis, int width, int bands, std::vector<double>& gram, bool real)
{
    if (!real)
        return orthonormalize(basis, width, 0, bands, gram) == bands;
    const int rows = 2 * width;
    const auto size = static_cast<std::size_t>(bands) * bands;
    if (gram.size() < size)
        gram.resize(size);
    linalg::internal::syrk_lower('T', bands, rows, 1., reinterpret_cast<const double*>(basis.data()), rows, 0.,
                                 gram.data(), bands);
    double defect2 = 0;
    for (int j = 0; j < bands; ++j)
    {
        const auto* column = gram.data() + static_cast<std::size_t>(j) * bands;
        const double diagonal = column[j] - 1;
        defect2 += diagonal * diagonal;
        for (int i = j + 1; i < bands; ++i)
            defect2 += 2 * column[i] * column[i];
    }
    constexpr double rounding = 32 * std::numeric_limits<double>::epsilon();
    if (defect2 <= bands * rounding * rounding)
        return true;
    return orthonormalize(basis, width, 0, bands, gram, true) == bands;
}

void normalize(Complex* v, int ng)
{
    AccReal norm2 = 0;
    for (int i = 0; i < ng; ++i)
        norm2 += std::norm(v[i]);
    if (norm2 > 0)
    {
        const AccReal scale = 1 / std::sqrt(norm2);
        for (int i = 0; i < ng; ++i)
            v[i] *= scale;
    }
}

} // namespace

DavidsonSolver::Start DavidsonSolver::start_basis_(const PWWorkspace& ws, std::vector<Complex>* seeds, bool predict,
                                                   ProjectorPanel* panel, const TrialImage* image)
{
    paw_ = panel && !panel->blocks.empty() ? panel : nullptr;
    if (image && (!predict || paw_))
        throw std::invalid_argument("PW: image reuse requires a norm-conserving trial");
    auto partner = conjugate_indices(ws);
    const int ng = ws.n_g;
    const int nb = n_bands_;
    basis_.clear();
    // Only a fixed-geometry SCF predictor may omit the independent pool.
    // A cached image belongs to the unchanged orthonormal Ritz block.
    int count = 0;
    if (predict && seeds && !seeds->empty() && ws.wfc.dimension() == 2 &&
        ws.wfc.shape()[0] == static_cast<std::size_t>(nb) && ws.wfc.shape()[1] == static_cast<std::size_t>(ng))
    {
        basis_.assign(ws.wfc.begin(), ws.wfc.end());
        count = nb;
    }
    const bool warm = count > 0 && count == nb;
    if (!warm)
    {
        count = init_subspace(*ws.gvec, ws.atom_wfc, ws.atom_pos_bohr, ws.wfc, nb, basis_, seeds, partner,
                              &panel_.overlaps);
    }
    // Arbitrary complex warm starts and unpaired kinetic seeds stay general.
    for (int b = 0; b < count && !partner.empty(); ++b)
    {
        if (!real_bloch(basis_.data() + static_cast<std::ptrdiff_t>(b) * ng, partner))
            partner.clear();
    }
    if (!panel)
        panel_.prepare(ws.point(), std::max(count, nb));
    // PAW keeps full columns for S V and B† V. Its conjugate map
    // still permits real rotations and paired FFTs.
    if (paw_)
    {
        for (int b = 0; b < count; ++b)
            project_real(basis_.data() + static_cast<std::ptrdiff_t>(b) * ng, partner);
    }
    pack_basis_(ws, paw_ ? std::span<const int>{} : std::span<const int>(partner), count, panel ? *panel : panel_);
    const int width = pairs_.empty() ? ng : static_cast<int>(pairs_.size());
    const bool matched = image != nullptr && !image->applied.empty();
    if (matched &&
        (image->applied.size() != static_cast<std::size_t>(nb) * width || image->potential.size() != ws.V_eff_r.size()))
        throw std::invalid_argument("PW: trial image dimensions changed");
    if (warm && !matched && !prepare_trial(basis_, width, nb, panel_.overlaps, !pairs_.empty()))
    {
        // The original trial is still in ws, so enrich it with independent seeds.
        return start_basis_(ws, seeds, false, panel, nullptr);
    }
    return {count, warm, std::move(partner)};
}

AccReal DavidsonSolver::form_residuals_(PWWorkspace& ws, std::span<const double> eigenvalues, int width, int first)
{
    for (int b = first; b < static_cast<int>(eigenvalues.size()); ++b)
    {
        residual_norm2_[b] = 0;
        auto* residual = residuals_.data() + static_cast<std::ptrdiff_t>(b) * width;
        for (int ig = 0; ig < width; ++ig)
        {
            auto& R = residual[ig];
            const auto index = static_cast<std::ptrdiff_t>(b) * width + ig;
            R -= eigenvalues[b] * (paw_ ? ritz_metric_[index] : ws.wfc.data()[index]);
            residual_norm2_[b] += std::norm(R);
        }
        if (!std::isfinite(residual_norm2_[b]))
            throw std::runtime_error("PW Davidson: nonfinite residual");
        ws.eigenvalues[b] = eigenvalues[b];
    }
    return *std::ranges::max_element(residual_norm2_);
}

void DavidsonSolver::restart_basis_(const PWWorkspace& ws, std::span<const double> eigenvalues, int width)
{
    // Keep any adjacent Ritz vectors already rotated into the following
    // columns. append_corrections_ resizes both arrays to the new rank.
    std::copy_n(ws.wfc.data(), residuals_.size(), basis_.begin());
    if (paw_)
    {
        metric_ = ritz_metric_;
        paw_->coefficients = paw_->ritz;
    }
    restore_images_(ws, eigenvalues, width, applied_);
}

void DavidsonSolver::restore_images_(const PWWorkspace& ws, std::span<const double> eigenvalues, int width,
                                     std::span<Complex> images) const
{
    for (int b = 0; b < n_bands_; ++b)
    {
        const auto first = static_cast<std::ptrdiff_t>(b) * width;
        const auto* residual = residuals_.data() + first;
        auto* image = images.data() + first;
        for (int ig = 0; ig < width; ++ig)
            image[ig] = residual[ig] + eigenvalues[b] * (paw_ ? ritz_metric_[first + ig] : ws.wfc.data()[first + ig]);
    }
}

void DavidsonSolver::apply_block_(PWWorkspace& ws, int first, int end, ProjectorPanel& panel,
                                  std::span<const int> partner, std::span<const AccReal> kinetic, int workers,
                                  TrialImage* previous)
{
    const int width = static_cast<int>(kinetic.size());
    if (!previous || previous->applied.empty())
    {
        const auto offset = static_cast<std::size_t>(first) * width;
        auto* work = work_buf_.data();
        if (pairs_.empty())
        {
            apply_hamiltonian(ws, basis_.data() + offset, applied_.data() + offset, work, end - first, wave_fft_, panel,
                              partner, workers, first);
        }
        else
        {
            apply_packed_hamiltonian(ws, basis_.data() + offset, applied_.data() + offset, work, end - first, wave_fft_,
                                     panel, pairs_, workers, ws.wfc.data(), panel_.beta.data());
        }
        return;
    }

    // H_new ψ = H_old ψ + (V_new - V_old) ψ at fixed geometry. The local
    // FFT also adds Tψ, so subtract it in the stored basis. This O(ng·nb)
    // update around the FFTs saves both nonlocal projector contractions.
    auto& image = *previous;
    image.potential = ws.V_eff_r - image.potential;
    std::swap(image.potential, ws.V_eff_r);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1 && n_bands_ > 1)
#endif
    for (int b = 0; b < n_bands_; ++b)
    {
        auto* column = ws.wfc.data() + static_cast<std::ptrdiff_t>(b) * ws.n_g;
        wave_fft_.apply_local(ws, column, column, worker_grid(work_buf_.data(), ws.nr));
        const auto start = static_cast<std::ptrdiff_t>(b) * width;
        for (int i = 0; i < width; ++i)
        {
            const auto local = pairs_.empty() ? column[i] : pairs_[i].pack(column);
            applied_[start + i] = image.applied[start + i] + local - kinetic[i] * basis_[start + i];
        }
    }
    std::swap(image.potential, ws.V_eff_r);
}

void DavidsonSolver::select_corrections_(AccReal share)
{
    bands_.clear();
    for (int b = 0; b < n_bands_; ++b)
    {
        if (residual_norm2_[b] > tol_ * tol_ && residual_norm2_[b] >= share)
            bands_.push_back(b);
    }
}

int DavidsonSolver::append_corrections_(std::span<const AccReal> kinetic, std::span<const double> eigenvalues,
                                        int count, int capacity, std::span<const int> partner)
{
    const bool real = !partner.empty();
    const int ng = static_cast<int>(kinetic.size());
    if (static_cast<int>(bands_.size()) > capacity - count)
        bands_.resize(capacity - count);
    dropped_.clear();
    // A diagonal H can send the correction back into the Ritz space. Retry
    // just the rejected columns with raw residuals.
    for (const bool preconditioned : {true, false})
    {
        const int first = count;
        const int end = first + static_cast<int>(bands_.size());
        basis_.resize(static_cast<std::size_t>(end) * ng);
        for (int j = first; j < end; ++j)
        {
            const int b = bands_[j - first];
            const auto* residual = residuals_.data() + static_cast<std::ptrdiff_t>(b) * ng;
            auto* delta = basis_.data() + static_cast<std::ptrdiff_t>(j) * ng;
            if (preconditioned)
            {
                precondition(kinetic, residual, eigenvalues[b], delta);
            }
            else
            {
                std::copy_n(residual, ng, delta);
            }
            if (paw_)
                project_real(delta, partner);
            normalize(delta, ng);
        }
        count = paw_ ? paw_->orthogonalize(basis_, metric_, ng, first, end, real, preconditioned ? &dropped_ : nullptr)
                     : orthonormalize(basis_, ng, first, end, panel_.overlaps, real, kNullCorrection2,
                                      preconditioned ? &dropped_ : nullptr);
        if (!preconditioned || dropped_.empty())
            break;
        for (int& j : dropped_)
            j = bands_[j - first];
        bands_.swap(dropped_);
    }
    basis_.resize(static_cast<std::size_t>(count) * ng);
    applied_.resize(basis_.size());
    return count;
}

void DavidsonSolver::pack_basis_(const PWWorkspace& ws, std::span<const int> partner, int count,
                                 const ProjectorPanel& panel)
{
    pairs_.clear();
    kinetic_.clear();
    if (partner.empty())
        return;
    const int ng = ws.n_g;
    for (int i = 0; i < ng; ++i)
    {
        if (i <= partner[i])
        {
            pairs_.push_back({i, partner[i]});
            kinetic_.push_back(ws.gvec->ekin[i]);
        }
    }
    // Pairs are ordered by their smaller index, so packing left to
    // right never overwrites unread input, even for an in-place pack.
    const auto pack = [&](const Complex* input, Complex* output, std::size_t columns) {
        for (std::size_t b = 0; b < columns; ++b)
        {
            for (const auto& pair : pairs_)
                *output++ = pair.pack(input + b * ng);
        }
    };
    pack(basis_.data(), basis_.data(), count);
    basis_.resize(count * pairs_.size());
    if (&panel != &panel_)
        panel_.beta.resize(panel.coupling.size() * pairs_.size());
    pack(panel.beta.data(), panel_.beta.data(), panel.coupling.size());
}

void DavidsonSolver::expand_orbitals_(PWWorkspace& ws)
{
    if (pairs_.empty() || max_iter_ <= 0)
        return;
    const int width = static_cast<int>(pairs_.size());
    // The packed Ritz block occupies the prefix of wfc. Its residuals
    // are now dead, so use that storage to expand without aliasing.
    std::copy_n(ws.wfc.data(), residuals_.size(), residuals_.data());
    for (int b = 0; b < n_bands_; ++b)
    {
        const auto* row = residuals_.data() + static_cast<std::ptrdiff_t>(b) * width;
        auto* out = ws.wfc.data() + static_cast<std::ptrdiff_t>(b) * ws.n_g;
        for (int k = 0; k < width; ++k)
            pairs_[k].expand(row[k], out);
    }
}

// One preconditioned gradient step Q = qr(Ψ - D⁻¹R) in ascending
// Ritz order. QR preserves each prefix span of the updated orbitals.
// For small R the Rayleigh shifts are second order, so keep the trial
// energies. One O(width * nb²) QR replaces a second H application and
// an enlarged eigensolve. Only non-accepting smeared trials use this.
bool DavidsonSolver::predict_density_(PWWorkspace& ws, std::span<const AccReal> kinetic)
{
    const int width = static_cast<int>(kinetic.size());
    for (int b = 0; b < n_bands_; ++b)
    {
        const auto start = static_cast<std::ptrdiff_t>(b) * width;
        auto* column = applied_.data() + start;
        // Halving the regularization doubles the unscaled step at T = ε
        // while preserving its high-energy asymptote.
        precondition(kinetic, residuals_.data() + start, ws.eigenvalues[b], column,
                     rounded_units::rydberg_to_hartree / 2);
        for (int ig = 0; ig < width; ++ig)
            column[ig] += ws.wfc.data()[start + ig];
    }
    if (orthonormalize(applied_, width, 0, n_bands_, panel_.overlaps, !pairs_.empty()) != n_bands_)
        return false;
    std::copy_n(applied_.data(), residuals_.size(), ws.wfc.data());
    return true;
}

void DavidsonSolver::solve_frozen(PWWorkspace& ws)
{
    step(ws);
    // Certification applies H on the full sphere, even for one packed band.
    const auto certified = [&] {
        residuals_.resize(ws.n_g);
        // A stalled expansion can return before reaching its target. Check
        // the final Ritz vectors independently of the cached H images.
        const auto target = tol_ / kFinalSolveMargin;
        for (int b = 0; b < n_bands_; ++b)
        {
            const auto* c = ws.wfc.data() + static_cast<std::size_t>(b) * ws.n_g;
            auto* hpsi = residuals_.data();
            pw_apply_h(ws, c, hpsi, work_buf_.data());
            AccReal residual2 = 0;
            AccReal norm2 = 0;
            for (int g = 0; g < ws.n_g; ++g)
            {
                residual2 += std::norm(hpsi[g] - ws.eigenvalues[b] * c[g]);
                norm2 += std::norm(c[g]);
            }
            if (!std::isfinite(residual2))
                throw std::runtime_error("PW NSCF: nonfinite band residual");
            if (!(std::abs(norm2 - 1) <= 1e-8) || residual2 > target * target)
                return false;
        }
        return true;
    };
    if (certified())
        return;

    // Include extra partners in the Ritz space without changing the
    // spectrum used for occupations or the response projector.
    if (ws.n_g > n_bands_)
    {
        const int count = std::min(ws.n_g, n_bands_ + (n_bands_ + 7) / 8);
        DavidsonSolver wider(count, tol_, max_iter_, adaptive_restart_);
        wider.prepare(ws);
        wider.step(ws);
        if (certified())
            return;
    }
    if (adaptive_restart_)
    {
        // A rank-deficient correction can also stall before the adaptive
        // restart reaches the full sphere. Complete that same Rayleigh–Ritz
        // solve with the orthonormal Fourier basis. The response still
        // retains only the requested bands. Bound the dense basis by the
        // normal storage for the trial vectors and their H images.
        const auto ng = static_cast<std::size_t>(ws.n_g);
        if (ng <= 2 * subspace_capacity(ws.point(), n_bands_))
        {
            std::vector<Complex> fourier(ng * ng);
            for (std::size_t i = 0; i < ng; ++i)
                fourier[i * (ng + 1)] = 1;
            ws.wfc.resize({static_cast<std::size_t>(0)});
            step(ws, &fourier);
            if (certified())
                return;
        }
    }
    throw std::runtime_error("PW NSCF: unconverged band residual");
}

void DavidsonSolver::step(PWWorkspace& ws, std::vector<std::complex<AccReal>>* seeds, bool predict,
                          ProjectorPanel* panel, TrialRefinement refinement, std::span<const AccReal> occupations,
                          TrialImage* image)
{
    const int ng = ws.n_g;
    const int nb = n_bands_;
    const int nr = ws.nr;

    if (ng < nb)
    {
        throw std::invalid_argument("PW: too few plane waves at a k-point for the requested bands, "
                                    "increase ecut_ry.");
    }

    ws.eigenvalues.resize({static_cast<std::size_t>(nb)});

    // FFT work buffer for H·ψ (one grid per worker) — pre-allocated in
    // prepare(); guard against direct low-level use that skipped prepare().
    const int workers = fft_workers(nb, nr);
    if (work_buf_.size() < static_cast<std::size_t>(nr) * workers)
        work_buf_.resize(static_cast<std::size_t>(nr) * workers);
    wave_fft_.bind(ws);

    // Atomic wavefunctions, the lowest-T(G) plane waves, or the last Ritz block.
    auto [n_sub, warm, partner] = start_basis_(ws, seeds, predict, panel, image);
    // The first density is also provisional. Test progress in the full
    // Ritz block from the independent pool before investing in more H·V
    // and cubic diagonalizations of a potential about to change. A failed
    // warm start still needs the full enriched solve.
    const bool first_density = predict && paw_ == nullptr && ws.wfc.dimension() != 2;
    TrialProgress trial(refinement, warm, first_density, occupations, image);
    ws.wfc.resize({static_cast<std::size_t>(nb), static_cast<std::size_t>(ng)});
    auto& projectors = panel ? *panel : panel_;
    const std::span<const AccReal> kinetic = pairs_.empty() ? ws.gvec->ekin : kinetic_;

    const int width = static_cast<int>(kinetic.size());
    // Bound the rank by the full sphere, even for packed columns.
    int capacity = std::min(ng, std::max(n_sub, 8 * nb));
    basis_.reserve(static_cast<std::size_t>(capacity) * width);
    applied_.resize(basis_.size());
    applied_.reserve(static_cast<std::size_t>(capacity) * width);
    residuals_.resize(static_cast<std::size_t>(nb) * width);

    if (paw_)
    {
        n_sub = paw_->orthogonalize(basis_, metric_, ng, 0, n_sub, !partner.empty());
        if (n_sub < nb)
            throw std::runtime_error("PAW: insufficient independent starting vectors");
        ritz_metric_.resize(residuals_.size());
    }
    // ── Davidson iteration ──
    SubspaceHamiltonian subspace(width, !partner.empty());
    const AccReal tolerance2 = tol_ * tol_;
    bool reseed = warm;
    bool retain = false;
    auto* previous = warm ? image : nullptr;
    residual_norm2_.resize(nb);
    const auto rotate = [&](int first, int end) {
        const auto start = static_cast<std::size_t>(first) * width;
        subspace.rotate(basis_, end - first, ws.wfc.data() + start, first);
        subspace.rotate(applied_, end - first, residuals_.data() + start, first);
        if (paw_)
        {
            subspace.rotate(metric_, nb, ritz_metric_.data());
            subspace.rotate(paw_->coefficients, nb, paw_->ritz.data(), 0, static_cast<int>(paw_->coupling.size()));
        }
        return form_residuals_(ws, std::span(subspace.eigenvalues()).first(end), width, first);
    };
    for (int idavid = 0; idavid < max_iter_; ++idavid)
    {
        apply_block_(ws, subspace.size(), n_sub, projectors, partner, kinetic, workers, previous);
        previous = nullptr;
        subspace.extend(basis_, applied_, n_sub);
        // Keep the entire Ritz problem, but defer lifting an inactive
        // prefix through V and HV. With p deferred roots this
        // costs O(width * n_sub * (nb - p)) instead of two full rotations.
        // The first correction uses every unconverged root. Later trial
        // sweeps only correct roots above their share of the block budget.
        const auto share = trial.correction_share(nb);
        int first = 0;
        if (idavid > 0 && idavid + 1 < max_iter_ && paw_ == nullptr && !trial.needs_all(idavid))
        {
            first = subspace.deferred_prefix(residual_norm2_, std::max(tolerance2, share), capacity, ng);
        }
        auto worst = rotate(first, nb);
        // A crossing or a rotation within a cluster can reactivate a
        // deferred root. Old norms may guide expansion, but only fresh
        // residuals can certify convergence or a reusable trial image.
        if (first && (worst <= tolerance2 || trial.can_keep(residual_norm2_)))
        {
            worst = rotate(0, first);
            first = 0;
        }
        if (worst <= tolerance2)
        {
            reseed = false;
            retain = true;
            break;
        }
        const auto action = trial.assess(idavid, worst, residual_norm2_, idavid == max_iter_ - 1);
        if (action != TrialProgress::Action::expand)
        {
            retain = action == TrialProgress::Action::keep;
            reseed = action == TrialProgress::Action::reseed ||
                     (action == TrialProgress::Action::update && !predict_density_(ws, kinetic));
            break;
        }
        if (idavid == max_iter_ - 1)
            break;

        select_corrections_(std::min(worst, share));
        const int unconverged = static_cast<int>(bands_.size());
        // A thin restart can repeatedly discard the nearby roots needed
        // to resolve a cluster. If progress lags the geometric path to tol,
        // retain those directions through the remaining sweeps. The basis remains
        // bounded by the sphere and the original sweep budget.
        const bool needs_restart = capacity < ng && n_sub + unconverged > capacity;
        const AccReal fraction = static_cast<AccReal>(idavid) / (max_iter_ - 1);
        const bool on_track = worst < trial.initial_worst() * std::pow(tolerance2 / trial.initial_worst(), fraction);
        if (needs_restart && adaptive_restart_ && !on_track)
        {
            capacity = ng;
        }
        // The images H(Vc) = R + εψ of the retained Ritz block and its
        // projection diag(ε) need no new H·ψ.
        if (capacity < ng)
        {
            const int extra = paw_ ? 0
                                   : subspace.retain_neighbors(nb, unconverged, !warm && !adaptive_restart_ && on_track,
                                                               basis_, applied_, residuals_);
            if (needs_restart || extra > 0)
            {
                restart_basis_(ws, subspace.eigenvalues(), width);
                n_sub = nb + extra;
                subspace.restart(n_sub);
            }
        }
        if (n_sub >= capacity)
            continue;
        const int start = n_sub;
        n_sub = append_corrections_(kinetic, subspace.eigenvalues(), n_sub, capacity, partner);
        if (n_sub == start)
        {
            // Rank loss also returns the complete current Ritz block.
            rotate(0, first);
            break;
        }
    }
    if (image)
    {
        image->applied.clear();
        if (retain)
        {
            image->potential = ws.V_eff_r;
            image->applied.resize(residuals_.size());
            restore_images_(ws, subspace.eigenvalues(), width, image->applied);
        }
    }
    expand_orbitals_(ws);
    if (reseed)
        step(ws, seeds, false, panel, refinement);
}

} // namespace ATV::cpu::pw::internal
