#include "atomiverse/cpu/path/mecp.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cpu/minimize/lbfgs_history.h"
#include "atomiverse/cpu/minimize/line_search.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/path/internal/search_axes.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace ATV::cpu::frame::internal
{
// Restore values in the original buffers, including non-migrating columns.
// A surface may publish additional properties. Discard those before reuse.
struct FrameRestore
{
    static void apply(Frame& out, const Frame& point)
    {
        out.box = point.box;
        auto& entries = out.meta.entries_;
        std::erase_if(entries, [&](const auto& item) { return !point.meta.contains(item.first); });
        ++out.meta.generation_;
        for (const auto& [key, entry] : point.meta.entries())
        {
            auto& dst = entries.at(key);
            if (const auto* index = std::get_if<TagIndex>(&entry.value))
            {
                auto& cached = std::get<TagIndex>(dst.value);
                if (index->empty())
                {
                    cached.clear();
                }
                else if (cached != *index)
                {
                    throw std::invalid_argument("MECP: surface changed input tag index");
                }
                continue;
            }
            if (const auto* text = std::get_if<std::string>(&entry.value);
                text && text->size() > std::get<std::string>(dst.value).capacity())
                throw std::invalid_argument("MECP: surface discarded input string storage");
            dst = entry;
        }
        std::erase_if(out.blocks, [&](const auto& item) { return !point.blocks.contains(item.first); });
        for (const auto& [name, source] : point.blocks)
        {
            auto& target = out.blocks.at(name);
            const auto& columns = target.columns();
            for (auto it = columns.begin(); it != columns.end();)
            {
                auto here = it++;
                if (!source.columns().contains(here->first))
                    target.erase(here->first);
            }
            if (source.rows() != target.rows())
                throw std::invalid_argument("MECP: surface changed block size");
            for (const auto& [key, col] : source.columns())
            {
                const auto field = GhostField::read_stable(key, col.dtype(), col.cols(), "MECP");
                const auto dst = target.resolve_column(field);
                if (dst.cols != col.cols() || dst.dtype != col.dtype())
                    throw std::invalid_argument("MECP: surface changed column layout");
                const auto bytes = dst.row_bytes() * source.rows();
                if (bytes)
                    std::memcpy(dst.mutable_bytes(), source.resolve_column(field).bytes(), bytes);
            }
        }
    }
};
} // namespace ATV::cpu::frame::internal

namespace ATV::cpu::path
{
namespace
{
using minimizer::dot_local;
using minimizer::kParallelMinElements;
constexpr std::array positions{kAtom_x, kAtom_y, kAtom_z};
constexpr std::array forces{kAtom_fx, kAtom_fy, kAtom_fz};

void evaluate(Frame& surface, const Frame& point, const std::function<void(Frame&)>& fn)
{
    cpu::frame::internal::FrameRestore::apply(surface, point);
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    surface.meta.get(kEnergy) = nan;
    for (auto key : forces)
        std::fill_n(surface.span(key).data(), point.nlocal(), nan);
    fn(surface);
    auto changed = [&](auto key) {
        const bool present = point.has(key.block, key.key);
        return present != surface.has(key.block, key.key) ||
               (present &&
                !std::equal(point.span(key).data(), point.span(key).data() + point.nlocal(), surface.span(key).data()));
    };
    if (surface.nlocal() != point.nlocal() || surface.box.periodic() != point.box.periodic() || changed(kAtom_tag) ||
        changed(kAtom_type) || changed(kAtom_atomic_number) || changed(kAtom_x) || changed(kAtom_y) ||
        changed(kAtom_z) || units::has_frame_units(surface) != units::has_frame_units(point) ||
        (units::has_frame_units(point) && (units::frame_profile(point) != units::frame_profile(surface) ||
                                           (units::frame_profile(point) == "lj" &&
                                            units::reduced_reference(point) != units::reduced_reference(surface)))))
        throw std::invalid_argument("MECP: surface changed geometry, identities or units");
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            if (point.box.cell()(i, j) != surface.box.cell()(i, j))
                throw std::invalid_argument("MECP: surface changed cell");
        }
    }
    if (!std::isfinite(surface.meta.get(kEnergy)))
        throw std::invalid_argument("MECP: supply a finite energy");
    for (auto key : forces)
    {
        const auto* p = surface.span(key).data();
        if (!std::all_of(p, p + point.nlocal(), [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument("MECP: supply finite forces fx, fy, fz");
    }
}

std::vector<size_t> free_axes(const Frame& f)
{
    const auto mobile = cpu::minimizer::internal::mobile_count(f, false);
    TagIndex rows;
    std::vector<std::array<bool, 3>> frozen(f.nlocal());
    const auto tags = std::as_const(f).span(kAtom_tag);
    for (int i = 0; i < f.nlocal(); ++i)
    {
        if (f.blocks.contains("fixed_axes") && !rows.emplace(tags[i], i).second)
            throw std::invalid_argument("Supply unique atom tags");
        if (mobile && f.span(ATV::minimizer::kAtomFixed)[i])
            frozen[i].fill(true);
    }
    if (f.blocks.contains("fixed_axes"))
    {
        const auto& block = f.block("fixed_axes");
        for (const auto& key : internal::axis_columns)
        {
            if (!f.has(key.block, key.key) || block.columns().at(key.key).cols() != 1 ||
                block.columns().at(key.key).dtype() != key.dtype)
            {
                throw std::invalid_argument("Supply integer fixed_axes columns "
                                            "tag, fixed_x, fixed_y, fixed_z");
            }
        }
        std::unordered_set<int> seen;
        for (int i = 0; i < block.rows(); ++i)
        {
            int tag = f.span(internal::axis_columns[0])[i];
            if (!rows.contains(tag) || !seen.insert(tag).second)
                throw std::invalid_argument("Supply known, unique fixed_axes tags");
            for (int d = 0; d < 3; ++d)
            {
                int value = f.span(internal::axis_columns[d + 1])[i];
                if (value != 0 && value != 1)
                    throw std::invalid_argument("Set fixed_axes to 0 or 1");
                if (value)
                    frozen[rows.at(tag)][d] = true;
            }
        }
    }
    std::vector<size_t> axes;
    for (size_t i = 0; i < frozen.size(); ++i)
    {
        for (size_t d = 0; d < 3; ++d)
        {
            if (!frozen[i][d])
                axes.push_back(3 * i + d);
        }
    }
    return axes;
}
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
    const std::function<void(Frame&)>& a_;
    const std::function<void(Frame&)>& b_;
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
                 const std::function<void(Frame&)>& first, const std::function<void(Frame&)>& second)
        : a_(first), b_(second), max_step_(cap), dim(static_cast<int>(free.size())), trials(retries + 1), axes(free),
          points{Point(frame, dim), Point(frame, dim)}, a(frame), b(frame),
          history(memory, dim, [](double v) { return v; }), projected(dim), step(dim), next(dim)
    {

        for (int i = 0; i < frame.nlocal(); ++i)
        {
            for (auto key : positions)
            {
                if (!std::isfinite(frame.span(key)[i]))
                    throw std::invalid_argument("MECP: supply finite coordinates");
            }
        }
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
        evaluate(a, point.frame, a_);
        evaluate(b, point.frame, b_);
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

BigInt MECP::run(Frame& frame, BigInt max_iter)
{
    reason_ = "not_run";
    ea_ = eb_ = norm_ = missing;
    if (!a_ || !b_ || max_iter < 0)
        throw std::invalid_argument("MECP: set both surfaces and supply max_iter >= 0");
    rejected_ = 0;
    const auto axes = free_axes(frame);
    if (axes.empty() || axes.size() > std::numeric_limits<int>::max())
        throw std::invalid_argument("MECP: supply a nonempty mobile set of representable size");
    CrossingStep step(frame, axes, max_step_, memory_, max_backtracks_, a_, b_);
    Frame work(frame);
    minimizer::Minimize loop;
    if (units::has_frame_units(work))
    {
        // Electronic units share metal's energy and length. Only the driver
        // copy needs a unit style, not the callback snapshots.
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
    return step.updates();
}
} // namespace ATV::cpu::path
