#include "atomiverse/cpu/minimize/projected_gradient.h"
#include "atomiverse/core/iteration_status.h"
#include "atomiverse/cpu/minimize/internal/distance_components.h"
#include "atomiverse/cpu/minimize/line_search.h"
#include "atomiverse/cpu/minimize/vector_loop.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>

namespace ATV::cpu::minimizer {
using ATV::minimizer::kDistanceReaction;
using ATV::minimizer::kProjectedGradient;
using ATV::minimizer::Phase;
using internal::dense_limit;
using internal::positive;

DistanceConverged::DistanceConverged(double force, double tolerance)
    : force_(force), tol_(tolerance) {
    if (!positive(force) || !positive(tolerance) || tolerance >= 1)
        throw std::invalid_argument(
            "Use positive force and fractional distance thresholds");
}
Verdict DistanceConverged::verdict(const LoopState& s) {
    return s.metrics.max_force <= force_ && s.metrics.residual <= tol_
               ? Verdict::Converged
               : Verdict::Continue;
}

ProjectedGradient::ProjectedGradient(std::map<int, double> targets,
                                     double scale, double max_step,
                                     double tolerance, int projections,
                                     int trials)
    : targets_(std::move(targets)), scale_(scale), cap_(max_step),
      tol_(tolerance), projections_(projections), trials_(trials) {
    internal::validate_distance_parameters(targets_, scale, max_step, tolerance,
                                           projections, trials);
}

std::vector<DefaultBinding> ProjectedGradient::default_bindings() const {
    return {make_binding(Phase::line_search, 0),
            make_binding(Phase::convergence_check, 0)};
}

void ProjectedGradient::build(const BuildContext& ctx) {
    auto& f = ctx.frame;
    if (ctx.runtime.mpi_size != 1)
        throw std::invalid_argument("ProjectedGradient requires a single rank");
    previous_energy_.reset();
    revision_ = f.box.revision();
    internal::distance_components(f, targets_, tol_, mobile_, x_, edges_, ends_,
                                  fixed_residual_);
    const int n = f.nlocal();
    const auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
    origin_.resize(n);
    force_.resize(n);
    step_.resize(n);
    images_.resize(n);
    reaction_.resize(n);
    work_.resize(n);
    if (!project(f.box, false))
        throw std::runtime_error(
            "Initial distance projection exhausted its correction budget");
    for (int i = 0; i < n; ++i) {
        x[i] = x_[i][0];
        y[i] = x_[i][1];
        z[i] = x_[i][2];
    }
    internal::declare_distance_outputs(f);
}

// Preserve the low bits of the bond projection near stationarity.
static double dot(const Vec3& a, const Vec3& b) {
    return std::fma(a[2], b[2], std::fma(a[1], b[1], a[0] * b[0]));
}

// Solve JWJ^T lambda = residual. The small component factorization also
// detects dependent constraints when the right-hand side happens to vanish.
bool ProjectedGradient::solve(std::span<Edge> edges) {
    const int n = edges.size();
    if (n == 1) {
        auto& e = edges.front();
        e.lambda = e.residual / e.diag;
        return true;
    }
    if (n <= dense_limit) {
        double L[dense_limit][dense_limit];
        for (int i = 0; i < n; ++i) {
            auto& a = edges[i];
            a.lambda = a.residual;
            for (int j = 0; j <= i; ++j) {
                auto& b = edges[j];
                const int sign = mobile_[a.i] * ((a.i == b.i) - (a.i == b.j))
                                 + mobile_[a.j] * ((a.j == b.j) - (a.j == b.i));
                double v = sign * dot(a.r, b.r);
                for (int k = 0; k < j; ++k)
                    v = std::fma(-L[i][k], L[j][k], v);
                if (i == j) {
                    if (!(v > 1e-14 * a.diag))
                        throw std::domain_error(
                            "Rank-deficient distance Jacobian");
                    L[i][i] = std::sqrt(v);
                    a.lambda /= L[i][i];
                } else {
                    L[i][j] = v / L[j][j];
                    a.lambda = std::fma(-L[i][j], b.lambda, a.lambda);
                }
            }
        }
        for (int i = n - 1; i >= 0; --i) {
            for (int j = i + 1; j < n; ++j)
                edges[i].lambda =
                    std::fma(-L[j][i], edges[j].lambda, edges[i].lambda);
            edges[i].lambda /= L[i][i];
        }
        return true;
    }
    // Matrix-free diagonally preconditioned CG for large trees.
    double rr = 0;
    for (auto& e : edges) {
        e.lambda = 0;
        e.direction = e.residual / e.diag;
        rr += e.residual * e.direction;
    }
    const double threshold = rr * 1e-28;
    for (BigInt k = 0; k < 4LL * n && rr > threshold; ++k) {
        for (auto& e : edges)
            work_[e.i] = work_[e.j] = {0, 0, 0};
        for (auto& e : edges) {
            auto v = e.r * e.direction;
            if (mobile_[e.i])
                work_[e.i] = work_[e.i] + v;
            if (mobile_[e.j])
                work_[e.j] = work_[e.j] - v;
        }
        double curvature = 0;
        for (auto& e : edges) {
            e.product = e.r.dot(work_[e.i] - work_[e.j]);
            curvature += e.direction * e.product;
        }
        if (!positive(curvature))
            return false;
        double next = 0;
        for (auto& e : edges) {
            e.lambda += rr / curvature * e.direction;
            e.residual -= rr / curvature * e.product;
            next += e.residual * e.residual / e.diag;
        }
        for (auto& e : edges)
            e.direction = e.residual / e.diag + next / rr * e.direction;
        rr = next;
    }
    return std::isfinite(rr) && rr <= threshold;
}

bool ProjectedGradient::project(const Box& box, bool tangent) {
    // The geometry judged feasible must be the one the evaluator reads.
    if constexpr (sizeof(StorageReal) < sizeof(double)) {
        if (!tangent)
            for (auto& v : x_)
                for (int a = 0; a < 3; ++a)
                    v[a] = StorageReal(v[a]);
    }
    const auto project_component = [&](std::span<Edge> group) {
        for (int iter = 0;; ++iter) {
            bool feasible = true;
            for (auto& e : group) {
                auto& r = e.r;
                r = x_[e.i] - x_[e.j];
                box.min_image(r[0], r[1], r[2]);
                const double q = dot(r, r), d2 = e.target * e.target;
                e.diag = (mobile_[e.i] + mobile_[e.j]) * q;
                if (!positive(e.diag))
                    throw std::domain_error(
                        "Singular distance constraint direction");
                feasible &= q >= d2 * (1 - tol_) * (1 - tol_)
                            && q <= d2 * (1 + tol_) * (1 + tol_);
                e.residual = tangent ? dot(r, force_[e.i] * mobile_[e.i]
                                                  - force_[e.j] * mobile_[e.j])
                                     : 0.5 * (q - d2);
            }
            if (tangent && !feasible)
                throw std::domain_error(
                    "Force evaluation changed a constrained length");
            if (!tangent && group.size() == 1) {
                if (feasible)
                    break;
                if (iter == projections_)
                    return false;
                auto& e = group.front();
                e.lambda = (1 - e.target / std::sqrt(dot(e.r, e.r)))
                           / (mobile_[e.i] + mobile_[e.j]);
            } else {
                if (!solve(group))
                    return false;
                if (tangent || feasible)
                    break;
                if (iter == projections_)
                    return false;
            }
            // Accumulate the Newton displacement before adding it to a
            // potentially much larger absolute coordinate.
            for (const auto& e : group)
                work_[e.i] = work_[e.j] = {0, 0, 0};
            for (const auto& e : group) {
                for (int a = 0; a < 3; ++a) {
                    work_[e.i][a] = std::fma(e.r[a], e.lambda, work_[e.i][a]);
                    work_[e.j][a] = std::fma(e.r[a], -e.lambda, work_[e.j][a]);
                }
            }
            for (const auto& e : group)
                for (int i : {e.i, e.j}) {
                    if (mobile_[i])
                        x_[i] = x_[i] - work_[i];
                    work_[i] = {0, 0, 0};
                }
            if constexpr (sizeof(StorageReal) < sizeof(double)) {
                for (const auto& e : group)
                    for (int i : {e.i, e.j})
                        for (int a = 0; a < 3; ++a)
                            x_[i][a] = StorageReal(x_[i][a]);
            }
        }
        return true;
    };

    // Connected components own disjoint atoms, including fixed endpoints.
    // Keep the first failure in component order, as in a serial traversal.
    const int count = ends_.size();
    int failed = count;
    std::exception_ptr error;
    const bool parallel =
        count > 1 && 2 * edges_.size() >= kParallelMinElements;
#pragma omp parallel for schedule(static) if (parallel)
    for (int i = 0; i < count; ++i) {
        const int start = i ? ends_[i - 1] : 0;
        auto group = std::span(edges_).subspan(start, ends_[i] - start);
        std::exception_ptr cause;
        try {
            if (project_component(group))
                continue;
        } catch (...) {
            cause = std::current_exception();
        }
#pragma omp critical(distance_projection_failure)
        {
            if (i < failed) {
                failed = i;
                error = cause;
            }
        }
    }
    if (error)
        std::rethrow_exception(error);
    return failed == count;
}

void ProjectedGradient::launch(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    if (f.box.revision() != revision_)
        throw std::invalid_argument("ProjectedGradient requires a fixed cell");
    if (ctx.at(Phase::line_search)) {
        search(ctx);
        return;
    }
    setup_output(ctx);
}

// Both the zero-step output hook and convergence_check see the physical
// forces after chunk reduction and reverse ghost communication.
void ProjectedGradient::setup_output(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    if (!ctx.stress_requested || !ctx.forces_requested)
        throw std::invalid_argument(
            "Request forces and stress for ProjectedGradient");
    const auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
    const auto fx = f.span(kAtom_fx), fy = f.span(kAtom_fy),
               fz = f.span(kAtom_fz);
    const auto reaction = f.span(kDistanceReaction),
               gradient = f.span(kProjectedGradient);
    const double energy = f.meta.get(kEnergy);
    if (!std::isfinite(energy))
        throw std::runtime_error("Nonfinite constrained energy");
    const auto image = f.span(kAtom_image);
    double sum_d2 = 0, max_d = 0;
    int mobile = 0;
    for (int i = 0; i < f.nlocal(); ++i) {
        mobile += mobile_[i];
        x_[i] = {x[i], y[i], z[i]};
        if (previous_energy_ && mobile_[i]) {
            // Compare committed positions in the same periodic image.
            auto delta = x_[i] - origin_[i];
            for (int j = 0; j < 3; ++j) {
                const double shift = double(image(i, j)) - images_[i][j];
                if (shift != 0)
                    for (int a = 0; a < 3; ++a)
                        delta[a] += f.box.cell()(a, j) * shift;
            }
            sum_d2 += delta.norm_squared();
            for (int a = 0; a < 3; ++a)
                max_d = std::max(max_d, std::abs(delta[a]));
        }
        origin_[i] = x_[i];
        for (int j = 0; j < 3; ++j)
            images_[i][j] = image(i, j);
        force_[i] = {fx[i], fy[i], fz[i]};
        if (!std::isfinite(force_[i].norm_squared()))
            throw std::runtime_error("Nonfinite physical force");
        reaction_[i] = {0, 0, 0};
    }
    if (!project(f.box, true))
        throw std::runtime_error("Distance tangent solve failed");
    md::Voigt6 virial;
    double residual = fixed_residual_;
    for (const auto& e : edges_) {
        auto v = e.r * (-e.lambda);
        for (int a = 0; a < 3; ++a) {
            reaction_[e.i][a] = std::fma(e.r[a], -e.lambda, reaction_[e.i][a]);
            reaction_[e.j][a] = std::fma(e.r[a], e.lambda, reaction_[e.j][a]);
        }
        virial.add_pair(e.r[0], e.r[1], e.r[2], v[0], v[1], v[2]);
        residual = std::max(residual,
                            std::abs(std::sqrt(dot(e.r, e.r)) / e.target - 1));
    }
    virial.flush_to(f.meta.get(kStress));
    slope_ = max_force_ = 0;
    for (int i = 0; i < f.nlocal(); ++i) {
        step_[i] = (force_[i] + reaction_[i]) * mobile_[i];
        slope_ += dot(step_[i], step_[i]);
        max_force_ = std::max(max_force_, std::sqrt(dot(step_[i], step_[i])));
        for (int d = 0; d < 3; ++d) {
            reaction(i, d) = reaction_[i][d];
            gradient(i, d) = -step_[i][d];
        }
    }
    if (!std::isfinite(slope_))
        throw std::runtime_error("Nonfinite tangent force");
    if (auto* m = ctx.runtime.loop.metrics) {
        m->energy = energy;
        m->energy_change =
            previous_energy_ ? std::abs(energy - *previous_energy_) : 1e30;
        m->has_displacement = previous_energy_.has_value();
        m->max_displacement = max_d;
        m->rms_displacement = std::sqrt(sum_d2 / (3. * std::max(1, mobile)));
        m->residual = residual;
        m->max_force = max_force_;
        m->rms_force = std::sqrt(slope_ / std::max(1, mobile));
    }
    previous_energy_ = energy;
}

void ProjectedGradient::search(const LaunchContext& ctx) {
    if (!max_force_)
        return;
    auto& f = ctx.frame;
    auto& opt = ctx.runtime.opt;
    if (!opt.reeval_forces)
        throw std::logic_error("Use ProjectedGradient with Minimize");
    const double base = f.meta.get(kEnergy);
    const auto stress = f.meta.get(kStress);
    auto place = [&](const std::vector<Vec3>& coords) {
        const auto x = f.span(kAtom_x), y = f.span(kAtom_y),
                   z = f.span(kAtom_z);
        const auto im = f.span(kAtom_image);
        for (int i = 0; i < f.nlocal(); ++i) {
            x[i] = coords[i][0];
            y[i] = coords[i][1];
            z[i] = coords[i][2];
            for (int d = 0; d < 3; ++d)
                im(i, d) = images_[i][d];
        }
    };
    auto restore = [&] {
        place(origin_);
        const auto fx = f.span(kAtom_fx), fy = f.span(kAtom_fy),
                   fz = f.span(kAtom_fz);
        for (int i = 0; i < f.nlocal(); ++i) {
            fx[i] = force_[i][0];
            fy[i] = force_[i][1];
            fz[i] = force_[i][2];
        }
        f.meta.get(kEnergy) = base;
        f.meta.get(kStress) = stress;
    };
    struct Trial {
        bool& active;
        bool saved;
        ~Trial() { active = saved; }
    } line{opt.line_search_trial, opt.line_search_trial},
        evaluation{ctx.runtime.exec.trial_evaluation,
                   ctx.runtime.exec.trial_evaluation};
    line.active = evaluation.active = true;
    const auto trial = [&](double alpha, bool) -> LsSample {
        for (int i = 0; i < f.nlocal(); ++i)
            for (int a = 0; a < 3; ++a)
                x_[i][a] = std::fma(step_[i][a], alpha, origin_[i][a]);
        try {
            if (!project(f.box, false))
                return {std::numeric_limits<double>::infinity()};
        } catch (const std::domain_error&) {
            return {std::numeric_limits<double>::infinity()};
        }
        place(x_);
        opt.reeval_forces(true);
        return {f.meta.get(kEnergy)};
    };
    // Include the rounding floor for drops below energy resolution.
    const double noise =
        32 * std::numeric_limits<double>::epsilon() * std::abs(base);
    try {
        const auto result = armijo_backtrack(
            trial, base + noise, -slope_, std::min(scale_, cap_ / max_force_),
            1e-4, 0.5, trials_, 0);
        if (result.ok)
            return;
    } catch (...) {
        restore();
        throw;
    }
    restore();
    if (auto* status = ctx.runtime.loop.status) {
        status->stop_requested = true;
        status->reason = "distance_search";
    }
}
} // namespace ATV::cpu::minimizer
