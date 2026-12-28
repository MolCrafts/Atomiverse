#include "atomiverse/cpu/path/eigenvector_following.h"
#include "atomiverse/cpu/component/optimizer.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cpu/path/internal/eigenvector_following.h"
#include <algorithm>
#include <cblas.h>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_set>
#include <utility>
extern "C" void dsyev_(const char*, const char*, const int*, double*,
                       const int*, double*, double*, const int*, int*);

namespace ATV::cpu::path {
namespace {
using internal::Vector;
constexpr std::array positions{kAtom_x, kAtom_y, kAtom_z};
constexpr std::array forces{kAtom_fx, kAtom_fy, kAtom_fz};

std::vector<size_t> free_axes(const Frame& f) {
    const auto mobile = cpu::minimizer::internal::mobile_count(f, false);
    TagIndex rows;
    std::vector<std::array<bool, 3>> frozen(f.nlocal());
    const auto tags = std::as_const(f).span(kAtom_tag);
    for (int i = 0; i < f.nlocal(); ++i) {
        if (!rows.emplace(tags[i], i).second)
            throw std::invalid_argument("Supply unique atom tags");
        if (mobile && f.span(ATV::minimizer::kAtomFixed)[i])
            frozen[i].fill(true);
    }
    if (f.blocks.contains("fixed_axes")) {
        const auto& block = f.block("fixed_axes");
        for (const auto& key : internal::fixed_axes)
            if (!f.has(key.block, key.key)
                || block.columns().at(key.key).cols() != 1
                || block.columns().at(key.key).dtype() != key.dtype)
                throw std::invalid_argument("Supply integer fixed_axes columns "
                                            "tag, fixed_x, fixed_y, fixed_z");
        std::unordered_set<int> seen;
        for (int i = 0; i < block.rows(); ++i) {
            int tag = f.span(internal::fixed_axes[0])[i];
            if (!rows.contains(tag) || !seen.insert(tag).second)
                throw std::invalid_argument(
                    "Supply known, unique fixed_axes tags");
            for (int d = 0; d < 3; ++d) {
                int value = f.span(internal::fixed_axes[d + 1])[i];
                if (value != 0 && value != 1)
                    throw std::invalid_argument("Set fixed_axes to 0 or 1");
                if (value)
                    frozen[rows.at(tag)][d] = true;
            }
        }
    }
    std::vector<size_t> axes;
    for (size_t i = 0; i < frozen.size(); ++i)
        for (size_t d = 0; d < 3; ++d)
            if (!frozen[i][d])
                axes.push_back(3 * i + d);
    return axes;
}

double checked_norm(const Vector& v) {
    double result = cblas_dnrm2(v.size(), v.data(), 1);
    if (!std::isfinite(result))
        throw std::domain_error("Nonfinite search vector");
    return result;
}
} // namespace

namespace internal {
bool saddle(double gradient, double tolerance, double curvature,
            double threshold, std::span<const double> spectrum) {
    return gradient <= tolerance && curvature < -threshold
           && std::ranges::count_if(
                  spectrum, [=](double x) { return x < -threshold; })
                  == 1;
}

// Project the old direction onto the best matching eigenspace. Its signed
// coefficients preserve orientation even when LAPACK rotates a repeated root.
void track_mode(const Vector& values, Vector& overlap) {
    size_t first = 0, last = 0;
    double best = 0;
    for (size_t i = 0; i < values.size();) {
        size_t j = i;
        double weight = 0;
        do {
            weight += overlap[j] * overlap[j];
            ++j;
        } while (j < values.size()
                 && values[j] - values[i]
                        <= 1e-10 * std::max(1., std::abs(values[i])));
        if (weight > best) {
            best = weight;
            first = i;
            last = j;
        }
        i = j;
    }
    if (!(best > 0))
        throw std::domain_error("Lost followed mode");
    for (size_t i = 0; i < values.size(); ++i)
        overlap[i] = i >= first && i < last ? overlap[i] / std::sqrt(best) : 0.;
}

void modal_step(const Vector& values, const Vector& gradient,
                const Vector& mode, double floor, double radius,
                Vector& numerator, Vector& p) {
    const double climb =
        2 * cblas_ddot(mode.size(), gradient.data(), 1, mode.data(), 1);

    for (size_t i = 0; i < gradient.size(); ++i)
        numerator[i] = climb * mode[i] - gradient[i];

    auto solve = [&](double shift) {
        for (size_t i = 0; i < p.size(); ++i)
            p[i] =
                numerator[i] / (std::max(floor, std::abs(values[i])) + shift);
        return checked_norm(p);
    };
    if (solve(0) > radius) {
        double lo = 0, hi = checked_norm(numerator) / radius;
        for (int i = 0; i < 60; ++i) {
            double mid = std::midpoint(lo, hi);
            if (solve(mid) > radius)
                lo = mid;
            else
                hi = mid;
        }
        solve(hi);
    }
}
} // namespace internal

EigenvectorFollowing::EigenvectorFollowing(double displacement, double radius,
                                           double max_radius,
                                           double gradient_tol,
                                           double curvature_tol,
                                           int initial_mode)
    : h_(displacement), radius_(radius), max_radius_(max_radius),
      gradient_tol_(gradient_tol), curvature_tol_(curvature_tol),
      initial_mode_(initial_mode) {
    for (double p : {h_, radius_, max_radius_, gradient_tol_, curvature_tol_})
        if (!std::isfinite(p) || p <= 0)
            throw std::invalid_argument(
                "Use positive finite search distances and tolerances");
    if (radius > max_radius || initial_mode < 0)
        throw std::invalid_argument(
            "Require radius <= max_radius and a nonnegative initial mode");
}
void EigenvectorFollowing::set_force_fn(std::function<void(Frame&)> fn) {
    evaluate_ = std::move(fn);
}

class EigenvectorFollowing::Step final : public Optimizer {
    EigenvectorFollowing& search;
    Frame& frame;
    Frame trial;
    std::vector<size_t> axes;
    size_t n;
    std::vector<TagInt> tags;
    static constexpr std::array identity{kAtom_type, kAtom_atomic_number};
    std::array<std::vector<int>, 2> species;
    Vector base;
    std::vector<StorageReal> coordinates;
    Vector g, work, scratch, mode;
    Vector H, lapack, b, p, delta;
    double radius;

    void evaluate(Frame& f, Vector& gradient) {
        constexpr double missing = std::numeric_limits<double>::quiet_NaN();
        for (auto key : forces)
            std::fill_n(f.span(key).data(), f.nlocal(), missing);
        f.meta.get(kEnergy) = missing;
        for (size_t d = 0; d < 3; ++d)
            std::copy_n(f.span(positions[d]).data(), tags.size(),
                        coordinates.data() + d * tags.size());
        search.evaluate_(f);
        if (f.nlocal() != static_cast<int>(tags.size())
            || (!std::equal(tags.begin(), tags.end(),
                            std::as_const(f).span(kAtom_tag).data())
                && !f.restore_import_order(tags.data(), f.nlocal())))
            throw std::domain_error("Evaluator changed atom identities");
        for (size_t d = 0; d < 3; ++d)
            if (!std::equal(coordinates.data() + d * tags.size(),
                            coordinates.data() + (d + 1) * tags.size(),
                            f.span(positions[d]).data()))
                throw std::domain_error("Evaluator moved atoms");
        for (size_t d = 0; d < identity.size(); ++d) {
            const auto key = identity[d];
            const auto& expected = species[d];
            if ((!expected.empty()) != f.has("atoms", key.key)
                || (!expected.empty()
                    && !std::equal(expected.begin(), expected.end(),
                                   f.span(key).data())))
                throw std::domain_error("Evaluator changed atom identities");
        }
        if (!std::isfinite(f.meta.get(kEnergy)))
            throw std::domain_error("Supply finite energy");
        const std::array cols{f.span(kAtom_fx), f.span(kAtom_fy),
                              f.span(kAtom_fz)};
        for (auto col : cols)
            for (int i = 0; i < f.nlocal(); ++i)
                if (!std::isfinite(col[i]))
                    throw std::domain_error(
                        "Supply finite forces on every axis");
        for (size_t j = 0; j < n; ++j)
            gradient[j] = -cols[axes[j] % 3][axes[j] / 3];
    }
    void publish() {
        for (auto columns : {positions, forces})
            for (auto key : columns)
                std::copy_n(trial.span(key).data(), tags.size(),
                            frame.span(key).data());
        frame.meta.get(kEnergy) = trial.meta.get(kEnergy);
        frame.meta.get(kStress) = trial.meta.get(kStress);
    }
    bool advance() {
        cblas_dgemv(CblasColMajor, CblasTrans, n, n, 1, H.data(), n, g.data(),
                    1, 0, b.data(), 1);

        for (int retry = 0; retry < 24; ++retry) {
            internal::modal_step(search.spectrum_, b, mode,
                                 search.curvature_tol_, radius, scratch, p);
            cblas_dgemv(CblasColMajor, CblasNoTrans, n, n, 1, H.data(), n,
                        p.data(), 1, 0, delta.data(), 1);
            bool moved = false;
            for (size_t j = 0; j < n; ++j) {
                auto key = positions[axes[j] % 3];
                auto row = axes[j] / 3;
                double x = base[j];
                StorageReal y = x + delta[j];
                if (!std::isfinite(y))
                    throw std::domain_error("Nonfinite trial coordinate");
                moved |= y != x;
                trial.span(key)[row] = y;
            }
            if (!moved)
                break;
            evaluate(trial, work);
            for (size_t i = 0; i < n; ++i)
                scratch[i] = search.spectrum_[i] * p[i];
            cblas_dgemv(CblasColMajor, CblasNoTrans, n, n, 1, H.data(), n,
                        scratch.data(), 1, 0, delta.data(), 1);
            for (size_t i = 0; i < n; ++i)
                scratch[i] = work[i] - g[i] - delta[i];
            double error =
                checked_norm(scratch)
                / std::max(search.gradient_norm_, checked_norm(delta));
            if (error > .5) {
                ++search.rejections_;
                radius *= .5;
                continue;
            }
            if (error < .1 && checked_norm(p) >= .95 * radius)
                radius = std::min(search.max_radius_, 2 * radius);
            publish();
            g.swap(work);

            return true;
        }
        return false;
    }

  public:
    Step(EigenvectorFollowing& owner, Frame& input, std::vector<size_t> free)
        : search(owner), frame(input), trial(input), axes(std::move(free)),
          n(axes.size()), coordinates(3 * frame.nlocal()), g(n), work(n),
          scratch(n), mode(n), H(n * n), lapack(34 * n), b(n), p(n), delta(n),
          radius(search.radius_) {}
    std::string name() const override { return "eigenvector_following"; }
    void build(const BuildContext&) override {
        auto ids = frame.span(kAtom_tag);
        tags.assign(ids.data(), ids.data() + frame.nlocal());
        base.resize(n);
        for (size_t d = 0; d < identity.size(); ++d)
            if (frame.has("atoms", identity[d].key)) {
                auto col = frame.span(identity[d]);
                species[d].assign(col.data(), col.data() + frame.nlocal());
            }
        search.mode_.resize(n);
        search.spectrum_.resize(n);
        for (auto key : positions) {
            auto col = frame.span(key);
            for (int i = 0; i < frame.nlocal(); ++i)
                if (!std::isfinite(col[i]))
                    throw std::domain_error("Nonfinite position");
        }

        evaluate(trial, g);
        publish();
    }
    void launch(const LaunchContext& ctx) override {
        if (ctx.step && !advance()) {
            ctx.runtime.loop.status->stop_requested = true;
            return;
        }
        // Richardson central differences of the physical gradient.
        for (size_t j = 0; j < n; ++j) {
            auto key = positions[axes[j] % 3];
            auto row = axes[j] / 3;
            double x = trial.span(key)[row];
            base[j] = x;
            double coarse = 0;
            for (double scale : {1., .5}) {
                double h = search.h_ * scale;
                const StorageReal plus = x + h, minus = x - h;
                const double right = plus - x, left = x - minus;
                const double product = left * right;
                if (!(left > 0 && right > 0 && product > 0
                      && std::isfinite(product))
                    || (scale != 1 && product >= coarse))
                    throw std::domain_error(
                        "Unrepresentable Hessian displacement");
                trial.span(key)[row] = plus;
                evaluate(trial, scratch);
                trial.span(key)[row] = minus;
                evaluate(trial, work);
                // The unequal three-point stencil has leading error proportional to left*right.
                for (size_t i = 0; i < n; ++i) {
                    const double derivative =
                        (left * (scratch[i] - g[i]) / right
                         + right * (g[i] - work[i]) / left)
                        / (left + right);
                    H[j * n + i] =
                        scale == 1 ? derivative
                                   : derivative
                                         + (derivative - H[j * n + i]) * product
                                               / (coarse - product);
                }
                coarse = product;
            }
            trial.span(key)[row] = x;
        }
        for (size_t j = 0; j < n; ++j)
            for (size_t i = 0; i <= j; ++i) {
                double v = std::midpoint(H[j * n + i], H[i * n + j]);
                if (!std::isfinite(v))
                    throw std::domain_error("Nonfinite Hessian");
                H[j * n + i] = H[i * n + j] = v;
            }
        // LAPACK replaces the symmetric Hessian by its column eigenvectors.
        auto& values = search.spectrum_;
        const int dim = n, lwork = lapack.size();
        int info;
        dsyev_("V", "U", &dim, H.data(), &dim, values.data(), lapack.data(),
               &lwork, &info);
        auto finite = [](double x) { return std::isfinite(x); };
        if (info || !std::ranges::all_of(values, finite)
            || !std::ranges::all_of(H, finite))
            throw std::domain_error("Invalid Hessian eigensystem");
        if (ctx.step == 0)
            mode[search.initial_mode_] = 1;
        else {
            cblas_dgemv(CblasColMajor, CblasTrans, n, n, 1, H.data(), n,
                        search.mode_.data(), 1, 0, mode.data(), 1);
            internal::track_mode(values, mode);
        }
        cblas_dgemv(CblasColMajor, CblasNoTrans, n, n, 1, H.data(), n,
                    mode.data(), 1, 0, search.mode_.data(), 1);
        search.curvature_ = 0;
        for (size_t i = 0; i < n; ++i)
            search.curvature_ += values[i] * mode[i] * mode[i];
        search.gradient_norm_ = checked_norm(g);
    }
};
Verdict SaddleConverged::verdict(const LoopState&) {
    if (internal::saddle(search.gradient_norm(), search.gradient_tol_,
                         search.curvature(), search.curvature_tol_,
                         search.spectrum()))
        return Verdict::Converged;
    return search.gradient_norm() == 0 ? Verdict::Stop : Verdict::Continue;
}

namespace {
class SearchLoop final : public Driver<ATV::minimizer::Phase> {
    void validate_components() const override {}

  public:
    BigInt run(Frame& frame, BigInt budget) {
        if (units::has_frame_units(frame))
            set_units(units::frame_profile(frame));
        compile();
        setup_pass(frame);
        BigInt moves = 0;
        try {
            backend_->prepare_run();
            step_once(0);
            while (poll_criteria_(moves, frame, backend_->context())
                       == Verdict::Continue
                   && moves < budget) {
                step_once(moves + 1);
                if (mutable_outer_status().stop_requested)
                    break;
                ++moves;
            }
        } catch (...) {
            teardown_pass();
            throw;
        }
        teardown_pass();
        return moves;
    }
};
} // namespace
BigInt EigenvectorFollowing::run(Frame& frame, BigInt max_iter) {
    SaddleConverged criterion(*this);
    return run(frame, max_iter, criterion);
}

BigInt EigenvectorFollowing::run(Frame& frame, BigInt max_iter,
                                 SaddleConverged& criterion) {
    if (&criterion.search != this)
        throw std::invalid_argument(
            "SaddleConverged must observe this optimizer");
    auto axes = free_axes(frame);
    const size_t n = axes.size();
    if (n > std::numeric_limits<int>::max() / 34)
        throw std::length_error("Too many free axes for LAPACK");
    if (!evaluate_ || max_iter < 0 || static_cast<size_t>(initial_mode_) >= n)
        throw std::invalid_argument("Set a force function, nonnegative budget "
                                    "and a mode within the free axes");
    iterations_ = rejections_ = 0;
    converged_ = false;

    Step step(*this, frame, std::move(axes));
    SearchLoop loop;
    loop.on(ATV::minimizer::Phase::search_direction).add_ref(step);
    loop.add_criterion_ref(criterion);
    iterations_ = loop.run(frame, max_iter);
    converged_ = loop.converged();
    return iterations_;
}
} // namespace ATV::cpu::path
