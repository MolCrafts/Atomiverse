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
#ifdef _OPENMP
#include <omp.h>
#endif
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
fftw_complex* worker_grid(fftw_complex* work_buf, int nr)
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
void add_projectors(const Complex* psi_g, Complex* Hpsi_g, int ng, int columns, ProjectorPanel& panel, bool real)
{
    const int np = static_cast<int>(panel.coupling.size());
    if (!np)
        return;
    // For Bloch-real columns the imaginary terms cancel in pairs. Interleaved
    // real and imaginary parts already form the 2G-row real matrix.
    const auto gemm = real ? dgemm_ : zgemm_;
    const char* adjoint = real ? "T" : "C";
    const int rows = real ? 2 * ng : ng;
    constexpr double one[] = {1, 0};
    constexpr double zero[] = {0, 0};
    const auto* beta = reinterpret_cast<const double*>(panel.beta.data());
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

    add_projectors(psi_g, Hpsi_g, ng, columns, panel, !partner.empty());
}

void pw_apply_h(const PWWorkspace& ws, const std::complex<AccReal>* psi_g, std::complex<AccReal>* hpsi_g,
                fftw_complex* work_buf)
{
    ProjectorPanel panel;
    for (const auto& atom : ws.kb_proj)
    {
        for (const auto& projector : atom)
            validate(projector, ws.n_g);
    }
    apply_hamiltonian(ws, psi_g, hpsi_g, work_buf, 1, WaveFFT{}, panel);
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
        if (paw)
        {
            metric_.reserve(capacity * ng);
            ritz_metric_.reserve(nb * ng);
        }
        basis_.reserve(capacity * ng);
        applied_.reserve(capacity * ng);
        residuals_.reserve(nb * ng);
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

    /// Combine rows with the lowest @p bands eigenvectors c. H is fixed during
    /// the solve, so H(Vc) = (HV)c. The ordinary transpose keeps Bloch phases.
    void rotate(const std::vector<Complex>& rows_in, int bands, Complex* output, int width = 0) const
    {
        const int stride = width ? width : ng_;
        const auto* in = reinterpret_cast<const double*>(rows_in.data());
        auto* out = reinterpret_cast<double*>(output);
        if (real_)
        {
            const int rows = 2 * stride;
            dgemm_("N", "N", &rows, &bands, &size_, one, in, &rows, real_vectors_.data(), &size_, zero, out, &rows);
            return;
        }
        zgemm_("N", "T", &stride, &bands, &size_, one, in, &stride, reinterpret_cast<const double*>(vectors_.data()),
               &size_, zero, out, &stride);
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
    int size_ = 0;
    linalg::CplxMatrix projected_, vectors_;
    linalg::RealMatrix real_projected_, real_vectors_;
    std::vector<double> eigenvalues_;
};

/// δ = −R/D with a preconditioner on the kinetic diagonal. The smooth positive
/// denominator stays finite at T = ε and approaches T − ε for high-energy modes.
void precondition(const PWWorkspace& ws, const Complex* residual, AccReal eigenvalue, Complex* delta)
{
    constexpr AccReal ry = rounded_units::rydberg_to_hartree;
    for (int ig = 0; ig < ws.n_g; ++ig)
    {
        const AccReal x = ws.gvec->ekin[ig] - eigenvalue;
        const AccReal d = x - ry;
        const AccReal denom = (ry + x + std::sqrt(ry * ry + d * d)) / 2;
        delta[ig] = -residual[ig] / denom;
    }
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
                                                   std::vector<int>& partner)
{
    const int ng = ws.n_g;
    const int nb = n_bands_;
    basis_.clear();
    // Only a fixed-geometry SCF predictor may omit the independent pool.
    // Reorthogonalize the retained Ritz block and always recompute H(V).
    int count = 0;
    if (predict && seeds && !seeds->empty() && ws.wfc.dimension() == 2 &&
        ws.wfc.shape()[0] == static_cast<std::size_t>(nb) && ws.wfc.shape()[1] == static_cast<std::size_t>(ng))
    {
        basis_.assign(ws.wfc.begin(), ws.wfc.end());
        count = orthonormalize(basis_, ng, 0, nb, panel_.overlaps);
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
    if (!partner.empty())
    {
        for (int b = 0; b < count; ++b)
            project_real(basis_.data() + static_cast<std::ptrdiff_t>(b) * ng, partner);
    }
    return {count, warm};
}

AccReal DavidsonSolver::form_residuals_(PWWorkspace& ws, std::span<const double> eigenvalues)
{
    residual_norm2_.assign(n_bands_, 0);
    for (int b = 0; b < n_bands_; ++b)
    {
        auto* residual = residuals_.data() + static_cast<std::ptrdiff_t>(b) * ws.n_g;
        for (int ig = 0; ig < ws.n_g; ++ig)
        {
            auto& R = residual[ig];
            R -= eigenvalues[b] * (paw_ ? ritz_metric_[b * ws.n_g + ig] : ws.wfc(b, ig));
            residual_norm2_[b] += std::norm(R);
        }
        if (!std::isfinite(residual_norm2_[b]))
            throw std::runtime_error("PW Davidson: nonfinite residual");
        ws.eigenvalues[b] = eigenvalues[b];
    }
    return *std::ranges::max_element(residual_norm2_);
}

void DavidsonSolver::restart_basis_(const PWWorkspace& ws, std::span<const double> eigenvalues)
{
    basis_.assign(ws.wfc.begin(), ws.wfc.end());
    if (paw_)
    {
        metric_ = ritz_metric_;
        paw_->coefficients = paw_->ritz;
    }
    applied_.resize(residuals_.size());
    for (int b = 0; b < n_bands_; ++b)
    {
        const auto first = static_cast<std::ptrdiff_t>(b) * ws.n_g;
        const auto* residual = residuals_.data() + first;
        auto* image = applied_.data() + first;
        for (int ig = 0; ig < ws.n_g; ++ig)
            image[ig] = residual[ig] + eigenvalues[b] * (paw_ ? ritz_metric_[first + ig] : ws.wfc(b, ig));
    }
}

int DavidsonSolver::append_corrections_(const PWWorkspace& ws, std::span<const double> eigenvalues, int count,
                                        int capacity, std::span<const int> partner)
{
    const int ng = ws.n_g;
    bands_.clear();
    for (int b = 0; b < n_bands_ && count + static_cast<int>(bands_.size()) < capacity; ++b)
    {
        if (residual_norm2_[b] > tol_ * tol_)
            bands_.push_back(b);
    }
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
                precondition(ws, residual, eigenvalues[b], delta);
            }
            else
            {
                std::copy_n(residual, ng, delta);
            }
            project_real(delta, partner);
            normalize(delta, ng);
        }
        count = paw_ ? paw_->orthogonalize(basis_, metric_, ng, first, end, !partner.empty(),
                                           preconditioned ? &dropped_ : nullptr)
                     : orthonormalize(basis_, ng, first, end, panel_.overlaps, !partner.empty(), kNullCorrection2,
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

void DavidsonSolver::solve_frozen(PWWorkspace& ws)
{
    step(ws);
    const auto certified = [&] {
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
                          ProjectorPanel* panel, TrialRefinement refinement)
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
    auto* work_buf = work_buf_.data();
    wave_fft_.bind(ws);

    // Atomic wavefunctions, the lowest-T(G) plane waves, or the last Ritz block.
    auto partner = conjugate_indices(ws);
    auto [n_sub, warm] = start_basis_(ws, seeds, predict, partner);
    ws.wfc.resize({static_cast<std::size_t>(nb), static_cast<std::size_t>(ng)});
    // Bound the subspace: once another expansion would exceed this many
    // columns, restart from the current Ritz block and its cached images.
    int capacity = std::min(ng, std::max(n_sub, 8 * nb));
    basis_.reserve(static_cast<std::size_t>(capacity) * ng);
    applied_.resize(static_cast<std::size_t>(n_sub) * ng);
    applied_.reserve(basis_.capacity());
    residuals_.resize(static_cast<std::size_t>(nb) * ng);
    if (!panel)
        panel_.prepare(ws.point(), std::max(n_sub, nb));

    paw_ = panel && !panel->blocks.empty() ? panel : nullptr;
    if (paw_)
    {
        n_sub = paw_->orthogonalize(basis_, metric_, ng, 0, n_sub, !partner.empty());
        if (n_sub < nb)
            throw std::runtime_error("PAW: insufficient independent starting vectors");
        ritz_metric_.resize(residuals_.size());
    }
    // ── Davidson iteration ──
    SubspaceHamiltonian subspace(ng, !partner.empty());
    const AccReal tolerance2 = tol_ * tol_;
    AccReal initial_worst = 0;
    for (int idavid = 0; idavid < max_iter_; ++idavid)
    {
        const auto offset = static_cast<std::size_t>(subspace.size()) * ng;
        apply_hamiltonian(ws, basis_.data() + offset, applied_.data() + offset, work_buf, n_sub - subspace.size(),
                          wave_fft_, panel ? *panel : panel_, partner, workers, subspace.size());
        subspace.extend(basis_, applied_, n_sub);
        subspace.rotate(basis_, nb, ws.wfc.data());
        subspace.rotate(applied_, nb, residuals_.data());
        if (paw_)
        {
            subspace.rotate(metric_, nb, ritz_metric_.data());
            subspace.rotate(paw_->coefficients, nb, paw_->ritz.data(), static_cast<int>(paw_->coupling.size()));
        }
        const auto worst = form_residuals_(ws, subspace.eigenvalues());
        if (worst <= tolerance2)
            return;
        // A change of potential can give good orbitals a large initial
        // residual. Judge a trial predictor after its two corrections,
        // before paying for independent seeds and their Hamiltonian images.
        // Only fixed occupations depend solely on the occupied subspace.
        // Smearing also needs reliable energies to redistribute charge.
        if (idavid == 0)
            initial_worst = worst;
        const bool fixed = refinement == TrialRefinement::fixed_warm || refinement == TrialRefinement::include_seeds;
        if (warm && idavid == (fixed ? 2 : 0) && worst > kPoorWarmStart2)
            break;

        // An unaccepted density changes H again. A fixed-occupation trial
        // may also start from independent seeds (including a poor-start
        // retry). Carry it forward only once its largest residual is small
        // enough for a warm start. Each avoided block saves H on the new
        // directions and both growing Ritz rotations.
        const bool can_predict =
            warm ? refinement != TrialRefinement::full && idavid == 2
                 : refinement == TrialRefinement::include_seeds && idavid >= 2 && worst <= kPoorWarmStart2;
        if (can_predict && worst < initial_worst)
            return;
        if (idavid == max_iter_ - 1)
            break;

        const int unconverged =
            static_cast<int>(std::ranges::count_if(residual_norm2_, [&](AccReal r2) { return r2 > tolerance2; }));
        // A thin restart can repeatedly discard the nearby roots needed
        // to resolve a cluster. If progress lags the geometric path to tol,
        // retain those directions through the remaining sweeps. The basis remains
        // bounded by the sphere and the original sweep budget.
        const bool needs_restart = capacity < ng && n_sub + unconverged > capacity;
        if (needs_restart && adaptive_restart_)
        {
            const AccReal fraction = static_cast<AccReal>(idavid) / (max_iter_ - 1);
            if (worst >= initial_worst * std::pow(tolerance2 / initial_worst, fraction))
                capacity = ng;
        }
        // The images H(Vc) = R + εψ of the retained Ritz block and its
        // projection diag(ε) need no new H·ψ.
        if (needs_restart && capacity < ng)
        {
            restart_basis_(ws, subspace.eigenvalues());
            subspace.restart(nb);
            n_sub = nb;
        }
        if (n_sub < capacity)
        {
            const int start = n_sub;
            n_sub = append_corrections_(ws, subspace.eigenvalues(), n_sub, capacity, partner);
            if (n_sub == start)
                break; // all bands converged / spanned — done
        }
    }
    if (warm)
        step(ws, seeds, false, panel, refinement);
}

} // namespace ATV::cpu::pw::internal
