#include "atomiverse/cpu/path/mecp.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cpu/minimize/lbfgs_history.h"
#include "atomiverse/cpu/minimize/line_search.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ATV::cpu::path {
namespace {
using minimizer::dot_local;
using minimizer::kParallelMinElements;
constexpr std::array positions{kAtom_x, kAtom_y, kAtom_z};
constexpr std::array forces{kAtom_fx, kAtom_fy, kAtom_fz};

struct CrossingCriterion {
    double gap_tol, force_tol;
    bool satisfied(double gap, double norm) const {
        return std::abs(gap) <= gap_tol && norm <= force_tol;
    }
};

void evaluate(Frame& surface, const Frame& point,
              const std::function<void(Frame&)>& fn) {
    surface = point;
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    surface.meta.get(kEnergy) = nan;
    for (auto key : forces)
        std::fill_n(surface.span(key).data(), point.nlocal(), nan);
    fn(surface);
    auto changed = [&](auto key) {
        const bool present = point.has(key.block, key.key);
        return present != surface.has(key.block, key.key)
               || (present
                   && !std::equal(point.span(key).data(),
                                  point.span(key).data() + point.nlocal(),
                                  surface.span(key).data()));
    };
    if (surface.nlocal() != point.nlocal()
        || surface.box.periodic() != point.box.periodic() || changed(kAtom_tag)
        || changed(kAtom_type) || changed(kAtom_atomic_number)
        || changed(kAtom_x) || changed(kAtom_y) || changed(kAtom_z)
        || units::has_frame_units(surface) != units::has_frame_units(point)
        || (units::has_frame_units(point)
            && (units::frame_profile(point) != units::frame_profile(surface)
                || (units::frame_profile(point) == "lj"
                    && units::reduced_reference(point)
                           != units::reduced_reference(surface)))))
        throw std::invalid_argument(
            "MECP: surface changed geometry, identities or units");
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            if (point.box.cell()(i, j) != surface.box.cell()(i, j))
                throw std::invalid_argument("MECP: surface changed cell");
    if (!std::isfinite(surface.meta.get(kEnergy)))
        throw std::invalid_argument("MECP: supply a finite energy");
    for (auto key : forces) {
        const auto* p = surface.span(key).data();
        if (!std::all_of(p, p + point.nlocal(),
                         [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument(
                "MECP: supply finite forces fx, fy, fz");
    }
}

struct Point {
    Frame frame;
    std::vector<double> x, g, n;
    double ea, eb;
    Point(const Frame& input, int dim) : frame(input), x(dim), g(dim), n(dim) {}
    double gap() const { return ea - eb; }
    double merit(double rho) const {
        return std::midpoint(ea, eb) + rho * std::abs(gap());
    }
};
} // namespace

MECP::MECP(double gap_tol, double force_tol, double max_step, int memory)
    : gap_tol_(gap_tol), force_tol_(force_tol), max_step_(max_step),
      memory_(memory) {
    for (double x : {gap_tol, force_tol, max_step})
        if (!std::isfinite(x) || x <= 0)
            throw std::invalid_argument(
                "MECP: tolerances and max_step must be finite and positive");
    if (memory <= 0)
        throw std::invalid_argument("MECP: memory must be positive");
}

BigInt MECP::run(Frame& frame, BigInt max_iter) {
    reason_ = "not_run";
    ea_ = eb_ = norm_ = missing;
    if (!a_ || !b_ || max_iter < 0)
        throw std::invalid_argument(
            "MECP: set both surfaces and supply max_iter >= 0");
    const auto mobile = minimizer::internal::mobile_count(frame, false);
    const int count = mobile.value_or(frame.nlocal());
    if (count <= 0 || count > std::numeric_limits<int>::max() / 3)
        throw std::invalid_argument(
            "MECP: supply a nonempty mobile set of representable size");
    std::vector<int> rows;
    rows.reserve(count);
    for (int i = 0; i < frame.nlocal(); ++i) {
        for (auto key : positions)
            if (!std::isfinite(frame.span(key)[i]))
                throw std::invalid_argument("MECP: supply finite coordinates");
        if (!mobile || !frame.span(ATV::minimizer::kAtomFixed)[i])
            rows.push_back(i);
    }
    const int dim = 3 * count;
    Point current(frame, dim), trial(frame, dim);
    Frame a, b;
    auto sample = [&](Point& point) {
        evaluate(a, point.frame, a_);
        evaluate(b, point.frame, b_);
        point.ea = a.meta.get(kEnergy);
        point.eb = b.meta.get(kEnergy);
        point.frame.meta.get(kEnergy) = std::midpoint(point.ea, point.eb);
        for (int k = 0; k < 3; ++k) {
            auto fa = a.span(forces[k]), fb = b.span(forces[k]),
                 mean = point.frame.span(forces[k]);
            auto pos = point.frame.span(positions[k]);
            for (int i = 0; i < frame.nlocal(); ++i)
                mean[i] = std::midpoint(fa[i], fb[i]);
            for (int j = 0; j < count; ++j) {
                int i = rows[j];
                point.x[3 * j + k] = pos[i];
                point.g[3 * j + k] = -mean[i];
                point.n[3 * j + k] = fb[i] - fa[i];
            }
        }
    };
    const CrossingCriterion criterion{gap_tol_, force_tol_};
    minimizer::LbfgsHistory history(memory_, dim, [](double v) { return v; });
    std::vector<double> projected(dim), step(dim), next(dim);
    auto dot = [dim](const auto& x, const auto& y) {
        return dot_local(x.data(), y.data(), dim);
    };
    sample(current);
    BigInt updates = 0;
    double norm = missing;
    for (;;) {
        const auto& n = current.n;
        const double nn = dot(n, n);
        constexpr double resolution =
            16 * std::numeric_limits<double>::epsilon();
        if (!std::isfinite(nn)
            || nn <= resolution * resolution
                         * std::max(1., dot(current.g, current.g))) {
            reason_ = "singular";
            norm = missing;
            break;
        }
        const double lambda = -dot(current.g, n) / nn;
#pragma omp parallel for simd if (parallel : dim >= kParallelMinElements)
        for (int j = 0; j < dim; ++j)
            projected[j] = current.g[j] + lambda * n[j];
        norm = std::sqrt(dot(projected, projected));
        if (criterion.satisfied(current.gap(), norm)) {
            reason_ = "converged";
            break;
        }
        if (updates == max_iter) {
            reason_ = "max_iter";
            break;
        }

        const double rho =
            std::abs(lambda) + std::max(1., .1 * std::abs(lambda));
        auto search = [&] {
            history.direction(projected.data(), step.data(), dim);
            // Project the quasi-Newton step and add the normal correction.
            const double correction = (dot(step, n) + current.gap()) / nn;
#pragma omp parallel for simd if (parallel : dim >= kParallelMinElements)
            for (int j = 0; j < dim; ++j)
                step[j] -= correction * n[j];
            const double slope =
                dot(current.g, step) - rho * std::abs(current.gap());
            const double length = std::sqrt(dot(step, step));
            if (!(length > 0 && std::isfinite(length)))
                return false;
            const double origin = current.merit(rho);
            const double noise =
                8 * std::numeric_limits<double>::epsilon()
                * std::max({std::abs(current.ea), std::abs(current.eb),
                            std::abs(origin)});
            auto phi = [&](double alpha, bool) {
                for (int k = 0; k < 3; ++k) {
                    auto pos = trial.frame.span(positions[k]);
                    for (int i = 0; i < count; ++i)
                        pos[rows[i]] =
                            current.x[3 * i + k] + alpha * step[3 * i + k];
                }
                sample(trial);
                double change = trial.merit(rho) - origin;
                // Below the resolution of the two absolute energies, integrate
                // their directional derivatives instead. The trapezoid is
                // exact for quadratics and second order for smooth gradients.
                if (std::abs(change) <= noise
                    && std::abs(alpha * slope) <= noise) {
                    double mean_change = 0, gap_change = 0;
                    for (int j = 0; j < dim; ++j) {
                        const double dx = trial.x[j] - current.x[j];
                        mean_change +=
                            dx * std::midpoint(current.g[j], trial.g[j]);
                        gap_change += dx * std::midpoint(n[j], trial.n[j]);
                    }
                    change = mean_change
                             + rho
                                   * (std::abs(current.gap() + gap_change)
                                      - std::abs(current.gap()));
                }
                return minimizer::LsSample{change};
            };
            return minimizer::armijo_backtrack(phi, 0., slope,
                                               std::min(1., max_step_ / length),
                                               1e-4, .5, 32, 0.)
                .ok;
        };
        if (!search()) {
            if (!history.stored()) {
                reason_ = "line_search_failed";
                break;
            }
            history.reset();
            if (!search()) {
                reason_ = "line_search_failed";
                break;
            }
        }
        // Hold the old multiplier fixed across the Lagrangian secant.
        history.save(current.x.data(), projected.data(), dim);
        for (int j = 0; j < dim; ++j)
            next[j] = trial.g[j] + lambda * trial.n[j];
        history.push(trial.x.data(), next.data(), dim);
        std::swap(current, trial);
        ++updates;
    }
    ea_ = current.ea;
    eb_ = current.eb;
    norm_ = norm;
    frame = std::move(current.frame);
    return updates;
}
} // namespace ATV::cpu::path
