/// Selected CI: determinants enter by the size of their coupling to the current
/// vector. Physical H uses spin-factorized Slater-Condon links.
#include "atomiverse/cpu/scf/internal/selected_ci.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include <algorithm>
#include <bit>
#include <cblas.h>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::scf::internal
{
SelectedSpace::SelectedSpace(const SelectedCI& method, const xt::xtensor<double, 2>& one,
                             const xt::xtensor<double, 4>& two, int electrons_per_spin)
    : options(method), h(one), g(two), n(static_cast<int>(one.shape(0))), occ(electrons_per_spin)
{
    if (n < 1 || n > selected_ci_max_orbitals || occ < 1 || occ > n || h.shape(1) != h.shape(0) ||
        !std::all_of(g.shape().begin(), g.shape().end(), [&](auto d) { return d == h.shape(0); }))
        throw std::invalid_argument("SelectedCI: invalid orbital or electron dimensions");
    capacity = static_cast<int>(std::min<long long>(options.max_strings(), choose(n, occ)));
    const int size = capacity * capacity;
    width = std::min(options.max_space(), size);
    for (auto* spin : {&alpha, &beta})
    {
        spin->strings.reserve(capacity);
        spin->strings.push_back((Mask{1} << occ) - 1);
        spin->remap.resize(capacity);
        spin->energy.resize(capacity);
        spin->first.resize(capacity + 1);
        spin->second.resize(capacity + 1);
        const int holes = occ * (n - occ);
        spin->singles.reserve(static_cast<std::size_t>(capacity) * std::min(capacity - 1, holes));
        spin->doubles.reserve(static_cast<std::size_t>(capacity) *
                              std::min(capacity - 1, holes * (occ - 1) * (n - occ - 1) / 4));
    }
    candidates.reserve(std::size_t{2} * capacity);
    coefficients_.reserve(size);
    coefficients_.push_back(1);
    residual.resize(size);
    diag.resize(size);
    basis.resize(static_cast<std::size_t>(size) * width);
    images.resize(basis.size());
    projected.resize(static_cast<std::size_t>(width) * width);
    ritz.resize(static_cast<std::size_t>(width) * width);
    eigenvalues.resize(width);
    work.resize(std::size_t{4} * width);

    // Selection always uses a != i, so only the delta_rs correction survives.
    maxima.resize(static_cast<std::size_t>(n) * n);
    for (int a = 0; a < n; ++a)
    {
        for (int i = 0; i < n; ++i)
        {
            double f = h(a, i);
            for (int j = 0; j < n; ++j)
                f -= 0.5 * g(a, j, j, i);
            f /= 2 * occ;
            for (int r = 0; r < n; ++r)
            {
                for (int s = 0; s < n; ++s)
                    maxima[a * n + i] = std::max(maxima[a * n + i], 0.5 * std::abs(g(a, i, r, s) + (r == s ? f : 0.)));
            }
        }
    }
}

void SelectedSpace::select(Spin& spin, int stride, int count, int step)
{
    candidates.clear();
    auto compact = [&] {
        std::ranges::sort(candidates);
        candidates.erase(std::ranges::unique(candidates).begin(), candidates.end());
        if (candidates.size() > static_cast<std::size_t>(capacity))
            throw std::length_error("SelectedCI: increase max_strings");
    };
    auto add = [&](Mask s) {
        if (candidates.size() == std::size_t{2} * capacity)
            compact();
        candidates.push_back(s);
    };
    for (int k = 0; k < static_cast<int>(spin.strings.size()); ++k)
    {
        const double weight = cblas_dnrm2(count, coefficients_.data() + static_cast<std::ptrdiff_t>(k) * stride, step);
        spin.remap[k] = -1;
        if (weight <= options.ci_coeff_cutoff())
            continue;
        spin.remap[k] = 0;
        const Mask s = spin.strings[k];
        add(s);
        for (Mask holes = s; holes; holes &= holes - 1)
        {
            const int i = std::countr_zero(holes);
            for (int a = 0; a < n; ++a)
            {
                if ((s >> a) & 1 || maxima[a * n + i] * weight <= options.select_cutoff())
                    continue;
                const Mask single = s ^ (Mask{1} << i) ^ (Mask{1} << a);
                add(single);
                if (i >= occ || a < occ)
                    continue;
                for (int j = 0; j < i; ++j)
                {
                    if ((s >> j) & 1)
                    {
                        for (int b = a + 1; b < n; ++b)
                        {
                            if (!((s >> b) & 1) && 0.5 * std::abs(g(a, i, b, j)) * weight > options.select_cutoff())
                                add(single ^ (Mask{1} << j) ^ (Mask{1} << b));
                        }
                    }
                }
            }
        }
    }
    compact();
    if (candidates.empty())
        throw std::runtime_error("SelectedCI: pruning removed all strings");
    for (int k = 0; k < static_cast<int>(spin.strings.size()); ++k)
    {
        if (spin.remap[k] >= 0)
        {
            spin.remap[k] =
                static_cast<int>(std::ranges::lower_bound(candidates, spin.strings[k]) - candidates.begin());
        }
    }
    spin.strings.assign(candidates.begin(), candidates.end());
}

void SelectedSpace::enlarge()
{
    const int na = static_cast<int>(alpha.strings.size());
    const int nb = static_cast<int>(beta.strings.size());
    select(alpha, nb, nb, 1);
    select(beta, 1, na, nb);
    const int rows = static_cast<int>(alpha.strings.size());
    const int cols = static_cast<int>(beta.strings.size());
    std::fill_n(residual.begin(), rows * cols, 0.);
    for (int i = 0; i < na; ++i)
    {
        if (alpha.remap[i] >= 0)
        {
            for (int j = 0; j < nb; ++j)
            {
                if (beta.remap[j] >= 0)
                    residual[alpha.remap[i] * cols + beta.remap[j]] = coefficients_[i * nb + j];
            }
        }
    }
    coefficients_.assign(residual.begin(), residual.begin() + static_cast<std::ptrdiff_t>(rows) * cols);
    connect(alpha);
    connect(beta);
    for (int i = 0; i < rows; ++i)
    {
        for (int j = 0; j < cols; ++j)
        {
            double value = alpha.energy[i] + beta.energy[j];
            for (Mask p = alpha.strings[i]; p; p &= p - 1)
            {
                for (Mask q = beta.strings[j]; q; q &= q - 1)
                {
                    const int a = std::countr_zero(p);
                    const int b = std::countr_zero(q);
                    value += g(a, a, b, b);
                }
            }
            diag[i * cols + j] = value;
        }
    }
}

// Store each spin's internal Hamiltonian once. Opposite-spin Coulomb
// terms depend on both indices and are contracted directly in apply().
void SelectedSpace::connect(Spin& spin)
{
    spin.singles.clear();
    spin.doubles.clear();
    const int m = static_cast<int>(spin.strings.size());
    for (int k = 0; k < m; ++k)
    {
        const Mask s = spin.strings[k];
        double energy = 0;
        for (Mask p = s; p; p &= p - 1)
        {
            const int i = std::countr_zero(p);
            energy += h(i, i);
            for (Mask q = p & (p - 1); q; q &= q - 1)
            {
                const int j = std::countr_zero(q);
                energy += g(i, i, j, j) - g(i, j, j, i);
            }
        }
        spin.energy[k] = energy;
        spin.first[k] = static_cast<int>(spin.singles.size());
        spin.second[k] = static_cast<int>(spin.doubles.size());
        for (int l = 0; l < m; ++l)
        {
            const Mask t = spin.strings[l];
            const Mask holes = s & ~t;
            const Mask parts = t & ~s;
            if (std::popcount(holes) == 2)
                spin.doubles.push_back({l, same_spin_double_element(s, holes, parts, g)});
            if (std::popcount(holes) != 1)
                continue;
            const int i = std::countr_zero(holes);
            const int a = std::countr_zero(parts);
            double v = h(i, a);
            for (Mask p = s & t; p; p &= p - 1)
            {
                const int j = std::countr_zero(p);
                v += g(i, a, j, j) - g(i, j, j, a);
            }
            spin.singles.push_back({l, i, a, jw_single_sign(s, i, a), v});
        }
    }
    spin.first[m] = static_cast<int>(spin.singles.size());
    spin.second[m] = static_cast<int>(spin.doubles.size());
}

void SelectedSpace::apply(const double* x, double* y) const
{
    const int rows = static_cast<int>(alpha.strings.size());
    const int cols = static_cast<int>(beta.strings.size());
#pragma omp parallel for schedule(static) if (rows * cols >= 1024)
    for (int i = 0; i < rows; ++i)
    {
        for (int j = 0; j < cols; ++j)
        {
            double sum = diag[i * cols + j] * x[i * cols + j];
            auto within = [&](const Spin& spin, int row, Mask other, int stride, int offset) {
                for (int k = spin.second[row]; k < spin.second[row + 1]; ++k)
                {
                    const auto& d = spin.doubles[k];
                    sum += d.value * x[offset + d.target * stride];
                }
                for (int k = spin.first[row]; k < spin.first[row + 1]; ++k)
                {
                    const auto& a = spin.singles[k];
                    double v = a.value;
                    for (Mask p = other; p; p &= p - 1)
                    {
                        const int r = std::countr_zero(p);
                        v += g(a.i, a.a, r, r);
                    }
                    sum += a.sign * v * x[offset + a.target * stride];
                }
            };
            within(alpha, i, beta.strings[j], cols, j);
            within(beta, j, alpha.strings[i], 1, i * cols);
            for (int k = alpha.first[i]; k < alpha.first[i + 1]; ++k)
            {
                const auto& a = alpha.singles[k];
                const double* row = x + static_cast<std::ptrdiff_t>(a.target) * cols;
                for (int l = beta.first[j]; l < beta.first[j + 1]; ++l)
                {
                    const auto& b = beta.singles[l];
                    sum += a.sign * b.sign * g(a.i, a.a, b.i, b.a) * row[b.target];
                }
            }
            y[i * cols + j] = sum;
        }
    }
}

std::size_t SelectedSpace::workspace_bytes() const
{
    auto bytes = [](const auto& v) { return v.capacity() * sizeof(v[0]); };
    auto links = [&](const Spin& s) {
        return bytes(s.strings) + bytes(s.remap) + bytes(s.first) + bytes(s.second) + bytes(s.singles) +
               bytes(s.doubles) + bytes(s.energy);
    };
    return links(alpha) + links(beta) + bytes(candidates) + bytes(maxima) + bytes(diag) + bytes(basis) + bytes(images) +
           bytes(projected) + bytes(ritz) + bytes(eigenvalues) + bytes(work) + bytes(residual) + bytes(coefficients_);
}

void SelectedSpace::precondition(std::span<double> direction, double eigenvalue) const
{
    for (std::size_t i = 0; i < direction.size(); ++i)
    {
        const double d = diag[i] - eigenvalue + options.level_shift();
        direction[i] /= std::copysign(std::max(std::abs(d), 1e-12), d);
    }
}

// Restart with the lowest Ritz vector. Each new column needs one H action.
// The small symmetric projection is column-major with leading dimension width.
void SelectedSpace::solve(double tolerance)
{
    const int size = static_cast<int>(coefficients_.size());
    const int limit = std::min(width, size);
    const int lwork = static_cast<int>(work.size());
    int k = 0;
    double previous = 0;
    for (int iteration = 0; iteration < options.max_iter(); ++iteration)
    {
        double* v = basis.data() + static_cast<std::size_t>(k) * size;
        double* hv = images.data() + static_cast<std::size_t>(k) * size;
        if (k == 0)
            std::ranges::copy(coefficients_, v);
        const double length = cblas_dnrm2(size, v, 1);
        if (!(length > 0))
            throw std::runtime_error("SelectedCI: empty Davidson direction");
        cblas_dscal(size, 1 / length, v, 1);
        apply(v, hv);
        ++matvecs_;
        const int m = k + 1;
        cblas_dgemv(CblasColMajor, CblasTrans, size, m, 1., basis.data(), size, hv, 1, 0.,
                    projected.data() + static_cast<std::ptrdiff_t>(k) * width, 1);
        std::copy_n(projected.begin(), width * m, ritz.begin());
        int info = 0;
        dsyev_("V", "U", &m, ritz.data(), &width, eigenvalues.data(), work.data(), &lwork, &info);
        if (info)
            throw std::runtime_error("SelectedCI: projected eigensolve failed");
        energy_ = eigenvalues[0];
        cblas_dgemv(CblasColMajor, CblasNoTrans, size, m, 1., basis.data(), size, ritz.data(), 1, 0.,
                    coefficients_.data(), 1);
        cblas_dgemv(CblasColMajor, CblasNoTrans, size, m, 1., images.data(), size, ritz.data(), 1, 0., residual.data(),
                    1);
        cblas_daxpy(size, -energy_, coefficients_.data(), 1, residual.data(), 1);
        norm_ = cblas_dnrm2(size, residual.data(), 1);
        if (norm_ < std::sqrt(tolerance) && (std::abs(energy_ - previous) < tolerance || norm_ < tolerance))
            return;
        previous = energy_;
        if (m == limit)
        {
            k = 0;
            continue;
        }
        precondition({residual.data(), coefficients_.size()}, energy_);
        for (int pass = 0; pass < 2; ++pass)
        {
            for (int j = 0; j < m; ++j)
            {
                const double* q = basis.data() + static_cast<std::size_t>(j) * size;
                cblas_daxpy(size, -cblas_ddot(size, q, 1, residual.data(), 1), q, 1, residual.data(), 1);
            }
        }
        if (cblas_dnrm2(size, residual.data(), 1) < 1e-14)
        {
            if (norm_ < std::sqrt(tolerance))
                return;
            throw std::runtime_error("SelectedCI: dependent Davidson direction");
        }
        std::copy_n(residual.begin(), size, v + size);
        ++k;
    }
    throw std::runtime_error("SelectedCI: Davidson iteration limit reached");
}

double SelectedSpace::macrocycle(double tolerance)
{
    const double previous = energy_;
    solve(tolerance);
    ++cycles_;
    return std::abs(energy_ - previous);
}

namespace
{
// Reuse the active-space CI and check slots. Canonical orbitals stay fixed.
using ATV::mc::Phase;

class SelectionStep : public Component
{
  public:
    SelectedSpace& space;
    const SelectedCI& options;
    const long long full;
    double tolerance, change = 0;
    SelectionStep(SelectedSpace& s, const SelectedCI& method, long long count)
        : space(s), options(method), full(count), tolerance(method.start_tol())
    {
    }
    [[nodiscard]] std::string name() const override { return "ci_solve"; }
    void launch(const LaunchContext& /*ctx*/) override
    {
        tolerance = std::max(tolerance * options.tol_decay_rate(), 100 * options.tol());
        change = space.macrocycle(tolerance);
    }
};

class SelectionCheck : public Criterion
{
    SelectionStep& step;

  public:
    explicit SelectionCheck(SelectionStep& s) : step(s) {}
    [[nodiscard]] std::string name() const override { return "ci_select"; }
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    void launch(const LaunchContext& ctx) override
    {
        auto& space = step.space;
        const double na = space.alphas().size();
        const double nb = space.betas().size();
        if ((na != step.full || nb != step.full) && step.change >= 1000 * step.options.tol())
            space.enlarge();
        ctx.runtime.loop.metrics->residual =
            std::max(std::abs(space.alphas().size() - na) / na, std::abs(space.betas().size() - nb) / nb);
    }
    Verdict verdict(const LoopState& state) override
    {
        return state.metrics.residual < 0.01 ? Verdict::Converged : Verdict::Continue;
    }
};

class SelectionLoop : public Driver<Phase>
{
    bool uses_electronic_frame() const override { return true; }
    void validate_components() const override {}
    bool phase_wants_forces(Phase /*unused*/) const override { return false; }

  public:
    SelectionLoop(SelectionStep& step, SelectionCheck& check)
    {
        on(Phase::casci).add_ref(step);
        on(Phase::check).add_ref(check);
        add_criterion_ref(check);
        set_serial_on_replica();
        build();
    }
    void run_selection(Frame& frame, int cap)
    {
        setup_pass(frame);
        try
        {
            for (int i = 0; i < cap; ++i)
            {
                mutable_outer_status().reset();
                step_once(i);
                if (poll_criteria_(i) != Verdict::Continue)
                    break;
            }
        }
        catch (...)
        {
            teardown_pass();
            throw;
        }
        teardown_pass();
    }
};
} // namespace

void SelectedSpace::adapt(Frame& frame)
{
    enlarge();
    std::ranges::fill(coefficients_, 0.);
    const auto size = static_cast<std::ptrdiff_t>(coefficients_.size());
    coefficients_[std::min_element(diag.begin(), diag.begin() + size) - diag.begin()] = 1.;
    coefficients_.front() += 1e-5;
    coefficients_.back() -= 1e-5;
    SelectionStep step(*this, options, choose(n, occ));
    SelectionCheck check(step);
    SelectionLoop loop(step, check);
    loop.run_selection(frame, n);
    solve(options.tol());
}
} // namespace ATV::cpu::scf::internal
