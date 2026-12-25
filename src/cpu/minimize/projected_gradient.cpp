#include "atomiverse/cpu/minimize/projected_gradient.h"
#include "atomiverse/core/iteration_status.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cpu/minimize/line_search.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ATV::cpu::minimizer {
using ATV::minimizer::kDistanceReaction;
using ATV::minimizer::kProjectedGradient;
using ATV::minimizer::Phase;
namespace {
constexpr int dense_limit = 24;
bool positive(double v) { return v > 0 && std::isfinite(v); }
} // namespace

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
    if (targets_.empty() || !positive(scale) || !positive(max_step)
        || !positive(tolerance) || tolerance >= 1 || projections < 1
        || trials < 1)
        throw std::invalid_argument(
            "Supply distance targets, positive step bounds, fractional "
            "tolerance and iteration budgets");
    for (auto [type, d] : targets_)
        if (type < 0 || !positive(d) || !positive(d * d))
            throw std::invalid_argument(
                "Use nonnegative bond types and finite positive distances");
}

std::vector<DefaultBinding> ProjectedGradient::default_bindings() const {
    return {make_binding(Phase::line_search, 0),
            make_binding(Phase::force, 100)};
}

void ProjectedGradient::build(const BuildContext& ctx) {
    auto& f = ctx.frame;
    if (ctx.runtime.mpi_size != 1)
        throw std::invalid_argument("ProjectedGradient requires a single rank");
    if (!f.has_bonded())
        throw std::invalid_argument(
            "Add Frame bonds for the selected constraint types");
    const int n = f.nlocal();
    revision_ = f.box.revision();
    const auto fixed = internal::mobile_count(f, false)
                           ? f.span(internal::kAtomFixed).data()
                           : nullptr;
    mobile_.resize(n);
    x_.resize(n);
    origin_.resize(n);
    force_.resize(n);
    step_.resize(n);
    images_.resize(n);
    reaction_.resize(n);
    work_.resize(n);
    const auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
    const auto tags = f.span(kAtom_tag);
    const auto& index = f.meta.get(kTagIndex);
    const auto nb = f.span(kAtom_num_bond), type = f.span(kAtom_bond_type);
    const auto partner = f.span(kAtom_bond_atom);
    std::vector<std::map<int, double>> adj(n);
    auto unused = targets_;
    for (int i = 0; i < n; ++i) {
        mobile_[i] = !fixed || !fixed[i];
        x_[i] = {x[i], y[i], z[i]};
        if (!std::isfinite(x_[i].norm_squared()))
            throw std::invalid_argument("Nonfinite initial coordinates");
        if (!index.contains(tags[i]) || index.at(tags[i]) != i)
            throw std::invalid_argument(
                "Rebuild the Frame index with unique tags");
        if (nb[i] < 0 || nb[i] > type.cols() || nb[i] > partner.cols())
            throw std::invalid_argument("Invalid Frame bond count");
        for (int k = 0; k < nb[i]; ++k) {
            const auto rule = targets_.find(type(i, k));
            if (rule == targets_.end())
                continue;
            unused.erase(rule->first);
            auto it = index.find(partner(i, k));
            if (it == index.end() || it->second < 0 || it->second >= n
                || tags[it->second] != partner(i, k))
                throw std::invalid_argument(
                    "Missing distance constraint partner tag");
            const int j = it->second;
            if (i == j || adj[i].contains(j))
                throw std::invalid_argument(
                    "Distance bonds require distinct endpoints and one target "
                    "per pair");
            adj[i][j] = adj[j][i] = rule->second;
        }
    }
    if (!unused.empty())
        throw std::invalid_argument("Add Frame bonds for each requested type");
    fixed_residual_ = 0;
    edges_.clear();
    ends_.clear();
    std::vector<bool> seen(n);
    std::vector<int> queue;
    for (int root = 0; root < n; ++root) {
        if (seen[root] || adj[root].empty())
            continue;
        const int start = edges_.size();
        queue.clear();
        queue.push_back(root);
        seen[root] = true;
        int anchors = 0;
        for (size_t k = 0; k < queue.size(); ++k) {
            const int i = queue[k];
            anchors += !mobile_[i];
            for (auto [j, d] : adj[i]) {
                if (!seen[j]) {
                    seen[j] = true;
                    queue.push_back(j);
                }
                if (i >= j)
                    continue;
                for (auto [l, a] : adj[j]) {
                    if (l <= j || !adj[i].contains(l))
                        continue;
                    double b = adj[i].at(l);
                    if (d + a <= b || d + b <= a || a + b <= d)
                        throw std::invalid_argument(
                            "Inconsistent or degenerate distance triangle");
                }
                if (!mobile_[i] && !mobile_[j]) {
                    auto r = x_[i] - x_[j];
                    f.box.min_image(r[0], r[1], r[2]);
                    fixed_residual_ =
                        std::max(fixed_residual_, std::abs(r.norm() / d - 1));
                    if (fixed_residual_ > tol_)
                        throw std::invalid_argument(
                            "Inconsistent fixed endpoints");
                    continue;
                }
                edges_.push_back({i, j, d, {}});
            }
        }
        const int count = int(edges_.size()) - start;
        // Trees rooted at at most one fixed atom have independent rows by leaf
        // elimination. Other graphs need an explicit numerical rank check.
        if (count > dense_limit
            && (anchors > 1 || count + 1 != int(queue.size())))
            throw std::invalid_argument("Large distance components require a "
                                        "tree with at most one fixed atom");
        if (count)
            ends_.push_back(edges_.size());
    }
    if (!project(f.box, false))
        throw std::runtime_error(
            "Initial distance projection exhausted its correction budget");
    for (auto key : {kDistanceReaction, kProjectedGradient}) {
        if (f.has(key.block, key.key)) {
            if (f.span(key).cols() != 3)
                throw std::invalid_argument(
                    "Use three-component distance output columns");
        }
    }
    for (int i = 0; i < n; ++i) {
        x[i] = x_[i][0];
        y[i] = x_[i][1];
        z[i] = x_[i][2];
    }
    for (auto key : {kDistanceReaction, kProjectedGradient})
        if (!f.has(key.block, key.key))
            f.block(key.block).insert(key.key,
                                      {ColDType::Acc, 3, ColGroup::Core, 0,
                                       kColNone, kDynamicFieldId});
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
                double v = sign * a.r.dot(b.r);
                for (int k = 0; k < j; ++k)
                    v -= L[i][k] * L[j][k];
                if (i == j) {
                    if (!(v > 1e-14 * a.diag))
                        throw std::domain_error(
                            "Rank-deficient distance Jacobian");
                    L[i][i] = std::sqrt(v);
                    a.lambda /= L[i][i];
                } else {
                    L[i][j] = v / L[j][j];
                    a.lambda -= L[i][j] * b.lambda;
                }
            }
        }
        for (int i = n - 1; i >= 0; --i) {
            for (int j = i + 1; j < n; ++j)
                edges[i].lambda -= L[j][i] * edges[j].lambda;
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
    int start = 0;
    for (int end : ends_) {
        auto group = std::span(edges_).subspan(start, end - start);
        start = end;
        for (int iter = 0;; ++iter) {
            bool feasible = true;
            for (auto& e : group) {
                auto& r = e.r;
                r = x_[e.i] - x_[e.j];
                box.min_image(r[0], r[1], r[2]);
                const double q = r.norm_squared(), d2 = e.target * e.target;
                e.diag = (mobile_[e.i] + mobile_[e.j]) * q;
                if (!positive(e.diag))
                    throw std::domain_error(
                        "Singular distance constraint direction");
                feasible &= q >= d2 * (1 - tol_) * (1 - tol_)
                            && q <= d2 * (1 + tol_) * (1 + tol_);
                e.residual = tangent ? r.dot(force_[e.i] * mobile_[e.i]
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
                e.lambda =
                    (1 - e.target / e.r.norm()) / (mobile_[e.i] + mobile_[e.j]);
            } else {
                if (!solve(group))
                    return false;
                if (tangent || feasible)
                    break;
                if (iter == projections_)
                    return false;
            }
            for (const auto& e : group) {
                auto delta = e.r * e.lambda;
                if (mobile_[e.i])
                    x_[e.i] = x_[e.i] - delta;
                if (mobile_[e.j])
                    x_[e.j] = x_[e.j] + delta;
            }
            if constexpr (sizeof(StorageReal) < sizeof(double)) {
                for (const auto& e : group)
                    for (int i : {e.i, e.j})
                        for (int a = 0; a < 3; ++a)
                            x_[i][a] = StorageReal(x_[i][a]);
            }
        }
    }
    return true;
}

void ProjectedGradient::launch(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    if (f.box.revision() != revision_)
        throw std::invalid_argument("ProjectedGradient requires a fixed cell");
    if (ctx.at(Phase::line_search)) {
        search(ctx);
        return;
    }
    if (ctx.runtime.opt.line_search_trial)
        return;
    if (!ctx.stress_requested || !ctx.forces_requested)
        throw std::invalid_argument(
            "Request forces and stress for ProjectedGradient");
    // The force slot normally flushes after its last binding. Consume the
    // accumulated physical forces here, including the zero-budget setup pass.
    if (auto* chunks = ctx.runtime.md.chunk_forces)
        chunks->flush();
    const auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
    const auto fx = f.span(kAtom_fx), fy = f.span(kAtom_fy),
               fz = f.span(kAtom_fz);
    const auto reaction = f.span(kDistanceReaction),
               gradient = f.span(kProjectedGradient);
    const double energy = f.meta.get(kEnergy);
    if (!std::isfinite(energy))
        throw std::runtime_error("Nonfinite constrained energy");
    int mobile = 0;
    for (int i = 0; i < f.nlocal(); ++i) {
        mobile += mobile_[i];
        origin_[i] = x_[i] = {x[i], y[i], z[i]};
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
        reaction_[e.i] = reaction_[e.i] + v;
        reaction_[e.j] = reaction_[e.j] - v;
        virial.add_pair(e.r[0], e.r[1], e.r[2], v[0], v[1], v[2]);
        residual = std::max(residual, std::abs(e.r.norm() / e.target - 1));
    }
    virial.flush_to(f.meta.get(kStress));
    slope_ = max_force_ = 0;
    for (int i = 0; i < f.nlocal(); ++i) {
        step_[i] = (force_[i] + reaction_[i]) * mobile_[i];
        slope_ += step_[i].norm_squared();
        max_force_ = std::max(max_force_, step_[i].norm());
        for (int d = 0; d < 3; ++d) {
            reaction(i, d) = reaction_[i][d];
            gradient(i, d) = -step_[i][d];
        }
    }
    if (!std::isfinite(slope_))
        throw std::runtime_error("Nonfinite tangent force");
    if (auto* m = ctx.runtime.loop.metrics) {
        m->energy = energy;
        m->residual = residual;
        m->max_force = max_force_;
        m->rms_force = std::sqrt(slope_ / std::max(1, mobile));
    }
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
    const auto image = f.span(kAtom_image);
    for (int i = 0; i < f.nlocal(); ++i)
        for (int d = 0; d < 3; ++d)
            images_[i][d] = image(i, d);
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
            x_[i] = origin_[i] + step_[i] * alpha;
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
