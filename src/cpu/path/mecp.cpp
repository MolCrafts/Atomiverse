#include "atomiverse/cpu/path/mecp.h"
#include "atomiverse/cpu/minimize/internal/search_axes.h"
#include "atomiverse/cpu/minimize/lbfgs_history.h"
#include "atomiverse/cpu/minimize/line_search.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/minimize/vector_loop.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::path
{
namespace
{
using minimizer::dot_local;
using minimizer::kParallelMinElements;
constexpr std::array positions{kAtom_x, kAtom_y, kAtom_z};
constexpr std::array forces{kAtom_fx, kAtom_fy, kAtom_fz};

struct Point
{
    Frame frame;
    std::vector<double> x, g, n;
    double ea = 0, eb = 0;
    Point(Frame input, int dim) : frame(std::move(input)), x(dim), g(dim), n(dim) {}
    [[nodiscard]] double gap() const { return ea - eb; }
    [[nodiscard]] double merit(double rho) const { return std::midpoint(ea, eb) + rho * std::abs(gap()); }
};

struct CrossingResiduals
{
    double gap, norm;
    std::string_view failure;
};

class CrossingCriterion final : public Criterion
{
    const CrossingResiduals& residuals;
    double gap_tol, force_tol;

  public:
    CrossingCriterion(const CrossingResiduals& r, double gap, double force)
        : residuals(r), gap_tol(gap), force_tol(force)
    {
    }
    [[nodiscard]] std::string name() const override { return "crossing"; }
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    void launch(const LaunchContext& /*ctx*/) override {}
    Verdict verdict(const LoopState& /*state*/) override
    {
        if (!residuals.failure.empty())
            return Verdict::Stop;
        return std::abs(residuals.gap) <= gap_tol && residuals.norm <= force_tol ? Verdict::Converged
                                                                                 : Verdict::Continue;
    }
};

class CrossingStep final : public Optimizer
{
    internal::StaticForces& a_;
    internal::StaticForces& b_;
    const double max_step_;
    const int dim, trials;
    const std::vector<size_t>& axes;
    std::array<Point, 2> points;
    int accepted = 0;
    Frame a, b;
    minimizer::LbfgsHistory history;
    std::vector<double> projected, step, next;
    double nn{}, lambda{};
    CrossingResiduals residuals_{};
    std::exception_ptr trial_error_;
    BigInt updates_ = 0, rejected_ = 0;

  public:
    Point& result() { return points[accepted]; }
    [[nodiscard]] const CrossingResiduals& residuals() const { return residuals_; }
    [[nodiscard]] const std::exception_ptr& trial_error() const { return trial_error_; }
    [[nodiscard]] BigInt updates() const { return updates_; }
    [[nodiscard]] BigInt rejected() const { return rejected_; }

    CrossingStep(const Frame& frame, const std::vector<size_t>& free, double cap, int memory, int retries,
                 internal::StaticForces& first, internal::StaticForces& second)
        : a_(first), b_(second), max_step_(cap), dim(static_cast<int>(free.size())), trials(retries + 1), axes(free),
          points{Point(frame, dim), Point(frame, dim)}, a(frame), b(frame),
          history(memory, dim, [](double v) { return v; }), projected(dim), step(dim), next(dim)
    {
    }
    [[nodiscard]] std::string name() const override { return "mecp"; }
    [[nodiscard]] bool provides_energy() const override { return true; }
    [[nodiscard]] bool provides_force() const override { return true; }

    // The first force stage measures the initial point. Later stages take
    // one step using the projection from the preceding accepted point.
    void launch(const LaunchContext& ctx) override
    {
        if (ctx.runtime.exec.initializing_forces)
        {
            sample(points[accepted]);
            project();
        }
        else if (ctx.step > 0)
        {
            try
            {
                if (advance())
                {
                    project();
                }
                else
                {
                    residuals_.failure = "line_search_failed";
                }
            }
            catch (...)
            {
                trial_error_ = std::current_exception();
                residuals_.failure = "trial_error";
            }
        }
        const auto& current = points[accepted];
        ctx.frame.meta.get(kEnergy) = current.frame.meta.get(kEnergy);
        for (auto key : positions)
            std::copy_n(current.frame.span(key).data(), ctx.frame.nlocal(), ctx.frame.span(key).data());
        for (auto key : forces)
            std::copy_n(current.frame.span(key).data(), ctx.frame.nlocal(), ctx.frame.span(key).data());
    }

  private:
    [[nodiscard]] double dot(const std::vector<double>& x, const std::vector<double>& y) const
    {
        return dot_local(x.data(), y.data(), dim);
    }
    void sample(Point& point)
    {
        for (auto* image : {&a, &b})
        {
            for (auto key : positions)
                std::copy_n(point.frame.span(key).data(), point.frame.nlocal(), image->span(key).data());
        }
        a_.evaluate(a);
        b_.evaluate(b);
        point.ea = a.meta.get(kEnergy);
        point.eb = b.meta.get(kEnergy);
        point.frame.meta.get(kEnergy) = std::midpoint(point.ea, point.eb);
        std::array<decltype(point.frame.span(kAtom_x).data()), 3> pos{};
        std::array<decltype(point.frame.span(kAtom_fx).data()), 3> mean;
        std::array<decltype(point.frame.span(kAtom_fx).data()), 3> fa;
        std::array<decltype(point.frame.span(kAtom_fx).data()), 3> fb;
        for (int k = 0; k < 3; ++k)
        {
            pos[k] = point.frame.span(positions[k]).data();
            fa[k] = a.span(forces[k]).data();
            fb[k] = b.span(forces[k]).data();
            mean[k] = point.frame.span(forces[k]).data();
            for (int i = 0; i < point.frame.nlocal(); ++i)
                mean[k][i] = std::midpoint(fa[k][i], fb[k][i]);
        }
        for (int j = 0; j < dim; ++j)
        {
            const auto i = axes[j] / 3;
            const auto k = axes[j] % 3;
            point.x[j] = pos[k][i];
            point.g[j] = -mean[k][i];
            point.n[j] = fb[k][i] - fa[k][i];
        }
    }
    void project()
    {
        const auto& current = points[accepted];
        residuals_.gap = current.gap();
        const auto& n = current.n;
        nn = dot(n, n);
        constexpr double resolution = 16 * std::numeric_limits<double>::epsilon();
        if (!std::isfinite(nn) || nn <= resolution * resolution * dot(current.g, current.g))
        {
            residuals_.failure = "singular";
            residuals_.norm = std::numeric_limits<double>::quiet_NaN();
            return;
        }
        lambda = -dot(current.g, n) / nn;
#pragma omp parallel for simd if (parallel : dim >= kParallelMinElements)
        for (int j = 0; j < dim; ++j)
            projected[j] = current.g[j] + lambda * n[j];
        residuals_.norm = std::sqrt(dot(projected, projected));
    }
    bool advance()
    {
        const auto& current = points[accepted];
        auto& trial = points[1 - accepted];
        const auto& n = current.n;
        const double rho = std::abs(lambda) + std::max(1., .1 * std::abs(lambda));
        auto search = [&] {
            history.direction(projected.data(), step.data(), dim);
            // Project the quasi-Newton step and add the normal correction.
            const double correction = (dot(step, n) + current.gap()) / nn;
#pragma omp parallel for simd if (parallel : dim >= kParallelMinElements)
            for (int j = 0; j < dim; ++j)
                step[j] -= correction * n[j];
            const double slope = dot(current.g, step) - rho * std::abs(current.gap());
            const double length = std::sqrt(dot(step, step));
            if (!(length > 0 && std::isfinite(length)))
                return false;
            const double origin = current.merit(rho);
            const double noise = 8 * std::numeric_limits<double>::epsilon() *
                                 std::max({std::abs(current.ea), std::abs(current.eb), std::abs(origin)});
            std::array xyz{trial.frame.span(kAtom_x), trial.frame.span(kAtom_y), trial.frame.span(kAtom_z)};
            auto phi = [&](double alpha, bool) {
                for (int j = 0; j < dim; ++j)
                    xyz[axes[j] % 3][axes[j] / 3] = current.x[j] + alpha * step[j];
                sample(trial);
                double change = trial.merit(rho) - origin;
                // Below the resolution of the two absolute energies, integrate
                // their directional derivatives instead. The trapezoid is
                // exact for quadratics and second order for smooth gradients.
                if (std::abs(change) <= noise && std::abs(alpha * slope) <= noise)
                {
                    double mean_change = 0;
                    double gap_change = 0;
                    for (int j = 0; j < dim; ++j)
                    {
                        const double dx = trial.x[j] - current.x[j];
                        mean_change += dx * std::midpoint(current.g[j], trial.g[j]);
                        gap_change += dx * std::midpoint(n[j], trial.n[j]);
                    }
                    change = mean_change + rho * (std::abs(current.gap() + gap_change) - std::abs(current.gap()));
                }
                return minimizer::LsSample{change};
            };
            const auto result =
                minimizer::armijo_backtrack(phi, 0., slope, std::min(1., max_step_ / length), 1e-4, .5, trials, 0.);
            rejected_ += result.n_value_evals - result.ok;
            return result.ok;
        };

        if (!search())
        {
            if (!history.stored())
                return false;
            history.clear();
            if (!search())
                return false;
        }
        // Hold the old multiplier fixed across the Lagrangian secant.
        history.save(current.x.data(), projected.data(), dim);
        for (int j = 0; j < dim; ++j)
            next[j] = trial.g[j] + lambda * trial.n[j];
        history.push(trial.x.data(), next.data(), dim);
        accepted = 1 - accepted;
        ++updates_;
        return true;
    }
};
} // namespace

MECP::MECP(double gap_tol, double force_tol, double max_step, int memory, int max_backtracks)
    : gap_tol_(gap_tol), force_tol_(force_tol), max_step_(max_step), memory_(memory), max_backtracks_(max_backtracks)
{
    if (max_backtracks < 0 || max_backtracks == std::numeric_limits<int>::max())
        throw std::invalid_argument("MECP: supply a representable nonnegative retry budget");
    for (double x : {gap_tol, force_tol, max_step})
    {
        if (!std::isfinite(x) || x <= 0)
            throw std::invalid_argument("MECP: tolerances and max_step must be finite and positive");
    }
    if (memory <= 0)
        throw std::invalid_argument("MECP: memory must be positive");
}

void MECP::set_units(std::string_view style)
{
    a_.set_units(style);
    b_.set_units(style);
}

BigInt MECP::run(Frame& frame, BigInt max_iter)
{
    reason_ = "not_run";
    ea_ = eb_ = norm_ = missing;
    if (max_iter < 0)
        throw std::invalid_argument("MECP: supply max_iter >= 0");
    rejected_ = 0;
    const auto axes = cpu::minimizer::internal::free_axes(frame);
    if (axes.empty() || axes.size() > std::numeric_limits<int>::max())
        throw std::invalid_argument("MECP: supply a nonempty mobile set of representable size");
    internal::StaticForces::Session on_a(a_, frame);
    internal::StaticForces::Session on_b(b_, frame);
    CrossingStep step(frame, axes, max_step_, memory_, max_backtracks_, a_, b_);
    Frame work(frame);
    minimizer::Minimize loop;
    if (units::has_frame_units(work))
    {
        // Electronic units share metal's energy and length. Only the driver
        // copy needs a style that Minimize knows.
        if (units::frame_profile(work) == "electronic")
            units::annotate(work, "metal");
        loop.set_units(units::frame_profile(work));
    }
    loop.on(ATV::minimizer::Phase::force).add_ref(step);
    loop.add_criterion(CrossingCriterion(step.residuals(), gap_tol_, force_tol_));
    if (max_iter == std::numeric_limits<BigInt>::max())
        throw std::invalid_argument("MECP: reserve one iteration for the initial evaluation");
    loop.build();
    loop.run(work, max_iter + 1);
    reason_ = loop.converged() ? "converged" : step.residuals().failure.empty() ? "max_iter" : step.residuals().failure;
    rejected_ = step.rejected();
    ea_ = step.result().ea;
    eb_ = step.result().eb;
    norm_ = step.residuals().norm;
    frame = std::move(step.result().frame);
    if (step.trial_error())
        std::rethrow_exception(step.trial_error());
    on_b.close();
    on_a.close();
    return step.updates();
}
} // namespace ATV::cpu::path
