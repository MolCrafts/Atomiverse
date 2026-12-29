/// @file benchmarks/perf/minimize/minimize_cpu.cpp
/// @brief minimize.optimizers-cpu: CPU minimizer cost per iteration (L-BFGS, CG, FIRE, SD)
///        and force-phase launch counts.
///
/// Separate Python measurement in metal units, Minimize.run(frame, 100) on
/// fresh 50,000-site chains, 49,999 harmonic bonds (K alternating 0.25, 1,
/// r0=1), x_i=10+i+0.01*(sin(i*sqrt(2))+cos(i*sqrt(3))), tolerances 1e-25.
/// AMD EPYC 9655, one thread, best of five after warm-up. Fletcher-Reeves
/// Armijo 0.241 s, PR+ strong Wolfe (c2=0.25) 0.188 s, L-BFGS Armijo 0.227 s.
/// The quadratic reference is analytic and has no executable time.
///
/// Variant MODEL-STYLE. Models:
///   - `rosen`: chained Rosenbrock over the 3N coordinates (--size N,
///     default 1000), O(N) with a tiny constant: the wall time is optimizer
///     and driver overhead (vector updates, history, line search, metrics,
///     Frame access).
///   - `lj`: perturbed fcc Lennard-Jones (PairLJCut + NeighborList),
///     --size the fcc side (4·side³ atoms, default 4).
/// Both count force-phase launches split into initial / line-search trial /
/// committed and declare themselves trial-invariant, so trial-force reuse
/// stays active. The criterion never converges: every sample runs --steps
/// iterations (default 200; lj 20, it relaxes to round-off in ~30) of a
/// fresh Frame and driver, built before the
/// samples; an optimizer that stops itself is an error.
///
/// Metrics: force_us_per_iter (wall inside the force slot, the initial force
/// call included; for lj the neighbor decision runs before the slot),
/// initial/trials/committed launches and the final energy of the last run.
/// Checks: the last run's final energy against an independent evaluation at
/// its final positions (the analytic function, or a fresh cpu::Evaluate),
/// the energy decrease, and an untimed run of the same optimizer to
/// convergence against an exact minimum (Rosenbrock: the local minimum
/// Newton's method finds on the analytic Hessian from that end point; lj:
/// the perfect fcc lattice energy from a direct lattice sum).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/perf.h"
#include "../md/lj_liquid.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/minimize/anisotropic_cell_relax.h"
#include "atomiverse/cpu/minimize/cell_relax.h"
#include "atomiverse/cpu/minimize/cg.h"
#include "atomiverse/cpu/minimize/fire.h"
#include "atomiverse/cpu/minimize/joint_cell_relax.h"
#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/minimize/projected_gradient.h"
#include "atomiverse/cpu/minimize/sd.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "distance_lj.h"
#include "fixed_axes.h"

#include "cell_lj.h"

namespace
{

using namespace ATV;
using namespace atv_perf;
using namespace atv_perf::minimize;
using Clock = std::chrono::steady_clock;

/// Force-phase launch counter and in-slot force time.
struct Counts
{
    long initial = 0, trials = 0, committed = 0;
    double force_s = 0; ///< wall inside the force slot
    Clock::time_point opened{};
    void tick(const cpu::LaunchContext& ctx)
    {
        if (ctx.runtime.exec.initializing_forces)
        {
            ++initial;
        }
        else if (ctx.runtime.exec.trial_evaluation)
        {
            ++trials;
        }
        else
        {
            ++committed;
        }
    }
};

constexpr double kRosenA = 10.0;

/// f = sum_k [a (q_{k+1} - q_k^2)^2 + (1 - q_k)^2] over q = (x0, y0, z0, x1,
/// ...) of @p n atoms; the global minimum is f* = 0 at q = 1, and a local
/// one has q_0 near -1.
double rosenbrock(int n, const std::vector<double>& q)
{
    double e = 0;
    const std::size_t dim = std::size_t{3} * n;
    for (std::size_t k = 0; k + 1 < dim; ++k)
    {
        const double t = q[k + 1] - q[k] * q[k];
        const double u = 1.0 - q[k];
        e += kRosenA * t * t + u * u;
    }
    return e;
}

double rosenbrock(const cpu::Frame& f)
{
    std::vector<double> q;
    const StorageReal* r[3] = {f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z)};
    q.reserve(std::size_t{3} * f.nlocal());
    for (int k = 0; k < 3 * f.nlocal(); ++k)
        q.push_back(r[k % 3][k / 3]);
    return rosenbrock(f.nlocal(), q);
}

/// The local minimum of the chained Rosenbrock function nearest @p f's
/// coordinates: Newton's method on the exact tridiagonal Hessian (Thomas
/// algorithm) until |grad| < 1e-12; throws unless it converges to a point
/// with a positive definite Hessian. Returns f at that point.
double rosenbrock_newton_minimum(const cpu::Frame& f)
{
    const int dim = 3 * f.nlocal();
    std::vector<double> q(static_cast<std::size_t>(dim));
    const StorageReal* r[3] = {f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z)};
    for (int k = 0; k < dim; ++k)
        q[static_cast<std::size_t>(k)] = r[k % 3][k / 3];
    const double a = kRosenA;
    std::vector<double> g(q.size());
    std::vector<double> d(q.size());
    std::vector<double> e(q.size());
    std::vector<double> c(q.size());
    for (int it = 0; it < 100; ++it)
    {
        double gmax = 0;
        for (int k = 0; k < dim; ++k)
        {
            const auto K = static_cast<std::size_t>(k);
            g[K] = 0;
            d[K] = 0;
            e[K] = 0;
            if (k + 1 < dim)
            {
                const double t = q[K + 1] - q[K] * q[K];
                g[K] += -4 * a * q[K] * t - 2 * (1 - q[K]);
                d[K] += -4 * a * t + 8 * a * q[K] * q[K] + 2;
                e[K] = -4 * a * q[K];
            }
            if (k > 0)
            {
                g[K] += 2 * a * (q[K] - q[K - 1] * q[K - 1]);
                d[K] += 2 * a;
            }
            gmax = std::max(gmax, std::abs(g[K]));
        }
        // LDL^T of the symmetric tridiagonal Hessian; every pivot > 0
        // means positive definite.
        bool positive = true;
        for (int k = 0; k < dim; ++k)
        {
            const auto K = static_cast<std::size_t>(k);
            if (k > 0)
            {
                const double l = e[K - 1] / d[K - 1];
                d[K] -= l * e[K - 1];
                g[K] -= l * g[K - 1];
            }
            positive &= d[K] > 0;
        }
        if (gmax < 1e-12)
        {
            if (!positive)
                throw std::runtime_error("Rosenbrock reference: stationary point is not a minimum");
            return rosenbrock(f.nlocal(), q);
        }
        for (int k = dim - 1; k >= 0; --k)
        {
            const auto K = static_cast<std::size_t>(k);
            c[K] = (g[K] - (k + 1 < dim ? e[K] * c[K + 1] : 0.0)) / d[K];
            q[K] -= c[K];
        }
    }
    throw std::runtime_error("Rosenbrock reference: Newton did not converge");
}

/// Chained Rosenbrock as a force provider. Pure function of the Frame.
class Rosenbrock : public cpu::Potential
{
  public:
    explicit Rosenbrock(Counts& c) : counts_(c) {}
    [[nodiscard]] std::string name() const override { return "rosenbrock"; }
    [[nodiscard]] bool trial_invariant() const override { return true; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        counts_.tick(ctx);
        const auto t0 = Clock::now();
        auto& f = ctx.frame;
        const int dim = 3 * f.nlocal();
        AccReal* fr[3] = {f.span(kAtom_fx), f.span(kAtom_fy), f.span(kAtom_fz)};
        const StorageReal* r[3] = {f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z)};
        auto q = [&](int k) { return r[k % 3][k / 3]; };
        double e = 0;
        for (int k = 0; k + 1 < dim; ++k)
        {
            const double qk = q(k);
            const double qn = q(k + 1);
            const double t = qn - qk * qk;
            const double u = 1.0 - qk;
            e += kRosenA * t * t + u * u;
            fr[k % 3][k / 3] -= -4.0 * kRosenA * t * qk - 2.0 * u;
            fr[(k + 1) % 3][(k + 1) / 3] -= 2.0 * kRosenA * t;
        }
        f.meta.get(kEnergy) += e;
        counts_.force_s += std::chrono::duration<double>(Clock::now() - t0).count();
    }

  private:
    Counts& counts_;
};

/// Brackets the LJ force slot without touching the frame.
class Probe : public cpu::Component
{
  public:
    Probe(Counts& c, bool opening) : counts_(c), opening_(opening) {}
    [[nodiscard]] std::string name() const override { return opening_ ? "probe_open" : "probe_close"; }
    [[nodiscard]] bool trial_invariant() const override { return true; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        if (opening_)
        {
            counts_.tick(ctx);
            counts_.opened = Clock::now();
            return;
        }
        counts_.force_s += std::chrono::duration<double>(Clock::now() - counts_.opened).count();
    }

  private:
    Counts& counts_;
    bool opening_;
};

cpu::Frame rosen_frame(int n)
{
    cpu::Frame f(n);
    for (int i = 0; i < n; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 1;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_x)[i] = -0.6 + 0.3 * std::sin(1.7 * i);
        f.span(kAtom_y)[i] = 0.4 + 0.3 * std::sin(2.3 * i);
        f.span(kAtom_z)[i] = 0.9 + 0.3 * std::sin(3.1 * i);
    }
    f.box = cpu::Box::cubic(1000.0);
    return f;
}

/// Energy per atom [ε] of the perfect fcc lattice under the shifted LJ
/// (ε = σ = 1, cutoff 2.5): a direct sum over lattice vectors.
double fcc_energy_per_atom()
{
    const double rc2 = kLjCutoff * kLjCutoff;
    const double s6c = 1.0 / (rc2 * rc2 * rc2);
    const double shift = 4.0 * (s6c * s6c - s6c);
    const int m = static_cast<int>(std::ceil(kLjCutoff / kFccA)) + 1;
    double e = 0;
    for (int a = -m; a <= m; ++a)
    {
        for (int b = -m; b <= m; ++b)
        {
            for (int c = -m; c <= m; ++c)
            {
                for (const auto& p : kFccBasis)
                {
                    const double d[3] = {(a + p[0]) * kFccA, (b + p[1]) * kFccA, (c + p[2]) * kFccA};
                    const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if (r2 == 0 || r2 >= rc2)
                        continue;
                    const double s6 = 1.0 / (r2 * r2 * r2);
                    e += 0.5 * (4.0 * (s6 * s6 - s6) - shift);
                }
            }
        }
    }
    return e;
}

/// One minimization: its frame, counters and driver.
struct Run
{
    Counts counts;
    Rosenbrock rosen{counts};
    Probe open{counts, true}, close{counts, false};
    cpu::Frame frame;
    cpu::minimizer::Minimize opt;
};

std::unique_ptr<Run> make_run(bool lj, int size, std::string_view style, int threads, double ftol)
{
    auto run = std::make_unique<Run>();
    run->frame = lj ? lj_frame(size) : rosen_frame(size);
    auto& opt = run->opt;
    if (threads > 0)
        opt.set_threads(threads);
    if (style == "lbfgs")
    {
        opt.set_optimizer(cpu::minimizer::LBFGS{});
    }
    else if (style == "cg")
    {
        opt.set_optimizer(cpu::minimizer::CG{});
    }
    else if (style == "fire")
    {
        opt.set_optimizer(cpu::minimizer::FIRE{});
    }
    else if (lj && style == "sd")
    {
        opt.set_optimizer(cpu::minimizer::SteepestDescent{0.001});
    }
    else
    {
        throw UsageError("unknown minimizer style " + std::string(style));
    }
    if (lj)
    {
        opt.set_evaluator(cpu::PairLJCut{1.0, 1.0, kLjCutoff});
        opt.set_neighbor(cpu::NeighborList<>{kLjCutoff, kLjSkin, 1, 0, true});
        opt.on(ATV::minimizer::Phase::force).add_ref(run->open, -2000);
        opt.on(ATV::minimizer::Phase::force).add_ref(run->close, 1000);
    }
    else
    {
        opt.on(ATV::minimizer::Phase::force).add_ref(run->rosen, 0);
    }
    opt.add_criterion(cpu::ForceConverged{0.0, ftol, 0.0, 0.0, 0.0});
    opt.build();
    return run;
}

ATV_PERF_CASE(s, {"minimize.distance-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Projected descent on periodic LJ dimers or chains",
                  {"lj", "tree"},
                  0.03,
                  1e-5})
{
    cpu::minimizer::Minimize opt;
    if (s.threads() > 0)
        opt.set_threads(s.threads());
    opt.set_evaluator(cpu::PairLJCut{1, 1, kLjCutoff});
    opt.set_neighbor(cpu::NeighborList<>{kLjCutoff, kLjSkin, 1, 0, true});
    measure_distance<cpu::minimizer::ProjectedGradient, cpu::minimizer::DistanceConverged>(s, opt);
}

// Same displaced lattice and long-minus-short interval as minimize.lbfgs-cuda.
ATV_PERF_CASE(s, {"minimize.lbfgs-cpu",
                  Backend::cpu,
                  Scope::difference,
                  "CPU L-BFGS iterations on the displaced LJ liquid",
                  {"lbfgs", "lbfgs-ls"},
                  0.03,
                  2e-5})
{
    using namespace atv_perf::liquid;
    log_init(LogConfig{.level = spdlog::level::warn});
    const int side = s.size(16);
    if (side < 1 || side * std::cbrt(1.0 / 0.0177) < 2 * kCutoff)
        throw UsageError("LJ box must span at least twice the cutoff");
    Counts counts;
    double final = 0;
    Probe probe{counts, true};
    auto minimize = [&](BigInt budget) {
        auto frame = displaced(side);
        cpu::minimizer::Minimize opt;
        opt.set_units("metal");
        if (s.threads() > 0)
            opt.set_threads(s.threads());
        opt.set_neighbor(cpu::NeighborList<>{kCutoff});
        opt.set_evaluator(cpu::PairLJCut{kEps, kSigma, kCutoff});
        cpu::minimizer::LBFGS lbfgs{5, 0.01, 10};
        using cpu::minimizer::LineSearchMode;
        lbfgs.set_line_search(s.variant() == "lbfgs-ls" ? LineSearchMode::Armijo : LineSearchMode::Fixed, 1e-4, 0.9,
                              0.1, 1e-6);
        opt.set_optimizer(std::move(lbfgs));
        counts = {};
        opt.on(ATV::minimizer::Phase::force).add_ref(probe, -2000);
        opt.build();
        const auto moves = opt.run(frame, budget);
        final = frame.meta.get(kEnergy);
        return moves;
    };
    s.warmup([&] {
        if (minimize(2) != 2)
            throw std::runtime_error("CPU L-BFGS stopped during warmup");
    });
    if (minimize(0) != 0)
        throw std::runtime_error("CPU L-BFGS moved at zero budget");
    const double initial = final;
    measure_lbfgs(s, side, minimize);
    s.metric("force_evaluations", counts.initial + counts.trials + counts.committed, "count");
    s.metric("final_energy", final, "eV");
    s.check_invariant("energy_increase", std::max(0.0, final - initial), 0.0, "eV",
                      "L-BFGS descends from the displaced lattice");
}

ATV_PERF_CASE(s, {"minimize.optimizers-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "CPU Minimize iterations: Rosenbrock, fcc LJ or a constrained harmonic ring",
                  {"lj-lbfgs", "lj-cg", "lj-fire", "lj-sd", "rosen-lbfgs", "rosen-cg", "rosen-fire", "fixed-axes-sd"},
                  0.03,
                  1e-5})
{
    // The per-step [info] lines would time the console, not the optimizer.
    log_init(LogConfig{.level = spdlog::level::warn});
    const std::string variant(s.variant());
    if (variant == "fixed-axes-sd")
    {
        measure_fixed_axes(s);
        return;
    }
    const bool lj = variant.starts_with("lj-");
    const std::string style = variant.substr(variant.find('-') + 1);
    const int size = s.size(lj ? 4 : 1000);
    // The perturbed fcc crystal relaxes to round-off in ~30 L-BFGS/CG
    // iterations, after which the line search stops the run: 20 keeps the
    // fixed budget inside the descent.
    const BigInt iters = s.steps(lj ? 20 : 200);
    if (lj && size * kFccA < 2.0 * (kLjCutoff + kLjSkin))
        throw UsageError("--size " + std::to_string(size) + ": the cell is below twice cutoff + skin");

    s.warmup([&] {
        auto run = make_run(lj, size, style, s.threads(), 0.0);
        run->opt.run(run->frame, static_cast<int>(iters));
    });
    std::vector<std::unique_ptr<Run>> runs;
    runs.reserve(s.repeats());
    for (int k = 0; k < s.repeats(); ++k)
        runs.push_back(make_run(lj, size, style, s.threads(), 0.0));
    const double e_initial = lj ? lj_energy(runs.front()->frame) : rosenbrock(runs.front()->frame);
    std::size_t next = 0;
    std::vector<long> done;
    s.measure(static_cast<double>(iters), "iteration", [&] {
        auto& run = *runs[next++];
        done.push_back(run.opt.run(run.frame, static_cast<int>(iters)));
    });
    for (const long d : done)
    {
        if (d != iters)
        {
            throw std::runtime_error("the optimizer stopped after " + std::to_string(d) + " of " +
                                     std::to_string(iters) + " iterations (lower --steps)");
        }
    }
    const Run& last = *runs.back();
    const double per = 1e6 / static_cast<double>(iters);
    s.metric("force_us_per_iter", per * last.counts.force_s, "us");
    s.metric("initial_launches", last.counts.initial, "count");
    s.metric("trial_launches", last.counts.trials, "count");
    s.metric("committed_launches", last.counts.committed, "count");
    const double e_final = last.frame.meta.get(kEnergy);
    s.metric("final_energy", e_final, "eV");

    const double e_check = lj ? lj_energy(last.frame) : rosenbrock(last.frame);
    s.check_cpu_twin("final_energy", e_final, e_check, 1e-10 * std::max(1.0, std::abs(e_check)), 0.0, "eV",
                     lj ? "fresh cpu::Evaluate at the final positions (neighbor list "
                          "rebuilt): the minimizer's reported energy is the energy of the "
                          "geometry it committed; equal up to summation order"
                        : "the analytic Rosenbrock function at the final positions: the "
                          "minimizer's reported energy is that of the committed geometry");
    s.check_invariant("energy_increase", std::max(0.0, e_final - e_initial), 0.0, "eV",
                      "every style descends from the perturbed start over "
                      "--steps iterations; a final energy above the initial "
                      "one is a broken step or line search");

    // Untimed: the same optimizer to convergence against the analytic
    // minimum.
    auto conv = make_run(lj, size, style, s.threads(), 1e-8);
    const long n_conv = conv->opt.run(conv->frame, 200000);
    s.metric("iterations_to_converge", static_cast<double>(n_conv), "count");
    if (lj)
    {
        const double ref = fcc_energy_per_atom();
        s.check_oracle("relaxed_energy_per_atom", lj_energy(conv->frame) / conv->frame.nlocal(), ref, 1e-9, 0.0,
                       "eV/atom",
                       "direct fcc lattice sum of the shifted LJ at reduced "
                       "density 0.8 (the perturbed start relaxes to the "
                       "perfect lattice); 1e-9 eV/atom bounds |F| < 1e-8");
    }
    else
    {
        // L-BFGS and CG settle in the local minimum (q_0 near -1, f = 3.86
        // at the default size), FIRE's inertia carries it to f* = 0.
        s.check_oracle("relaxed_energy", rosenbrock(conv->frame), rosenbrock_newton_minimum(conv->frame), 1e-10, 0.0,
                       "eV",
                       "exact local minimum of the chained Rosenbrock function "
                       "reached by Newton's method on its analytic "
                       "tridiagonal Hessian from the optimizer's end point "
                       "(positive definite verified); |F| < 1e-8 bounds "
                       "f - f_min far below 1e-10");
    }
}

// Same perturbed FCC liquid density as minimize.optimizers-cpu. Count every force
// evaluation, including setup, and report time per complete run so early
// termination cannot be mistaken for a faster iteration.
ATV_PERF_CASE(s, {"minimize.cell-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Variable-cell relaxation of periodic LJ at reduced density 0.8",
                  {"iso", "aniso", "joint"},
                  0.03,
                  1e-5})
{
    log_init(LogConfig{.level = spdlog::level::warn});
    const BigInt budget = s.steps(10);
    Counts counts;
    Probe probe{counts, true};
    cpu::minimizer::Minimize opt;
    opt.set_units("lj");
    if (s.threads() > 0)
        opt.set_threads(s.threads());
    constexpr double gain = 0.001;
    if (s.variant() == "aniso")
    {
        opt.set_optimizer(cpu::minimizer::AnisotropicCellRelax{0, gain});
        opt.add_criterion(cpu::StressConverged{0, 1e-10});
    }
    else
    {
        if (s.variant() == "joint")
        {
            cpu::minimizer::JointIsotropicRelax joint(0, 0.002);
            joint.set_cell_step(gain);
            opt.set_optimizer(std::move(joint));
            opt.add_criterion(cpu::ForceConverged{});
        }
        else
        {
            opt.set_optimizer(cpu::minimizer::IsotropicCellRelax{0, gain});
        }
        opt.add_criterion(cpu::PressureConverged{0, 1e-10});
    }
    auto shifted = cpu::PairLJCut{1, 1, kLjCutoff};
    shifted.set_energy_shift(false);
    opt.set_evaluator(std::move(shifted));
    opt.set_neighbor(cpu::NeighborList<>{kLjCutoff, kLjSkin});
    opt.on(ATV::minimizer::Phase::force).add_ref(probe, -2000);
    opt.build();
    const auto done = measure_cell(s, [&](cpu::Frame& frame) {
        counts = {};
        return opt.run(frame, budget);
    });
    const auto calls = counts.initial + counts.trials + counts.committed;
    s.metric("force_evaluations", calls, "count");
    s.check_invariant("extra_evaluations", calls - done - 1, 0, "count",
                      "one initial force evaluation plus one per cell update");
}

} // namespace
