#include "atomiverse/cpu/path/eigenvector_following.h"
#include "atomiverse/cpu/component/optimizer.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/internal/search_axes.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/path/internal/eigenvector_following.h"
#include <algorithm>
#include <cblas.h>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::path
{
namespace
{
using internal::Vector;
constexpr std::array positions{kAtom_x, kAtom_y, kAtom_z};
constexpr std::array forces{kAtom_fx, kAtom_fy, kAtom_fz};

double checked_norm(const Vector& v)
{
    double result = cblas_dnrm2(static_cast<int>(v.size()), v.data(), 1);
    if (!std::isfinite(result))
        throw std::domain_error("Nonfinite search vector");
    return result;
}
} // namespace

namespace internal
{
bool saddle(double gradient, double tolerance, double curvature, double threshold, std::span<const double> spectrum)
{
    return gradient <= tolerance && curvature < -threshold &&
           std::ranges::count_if(spectrum, [=](double x) { return x < -threshold; }) == 1;
}

// Project the old direction onto the best matching eigenspace. Its signed
// coefficients preserve orientation even when LAPACK rotates a repeated root.
void track_mode(const Vector& values, Vector& overlap)
{
    size_t first = 0;
    size_t last = 0;
    double best = 0;
    for (size_t i = 0; i < values.size();)
    {
        size_t j = i;
        double weight = 0;
        do
        {
            weight += overlap[j] * overlap[j];
            ++j;
        } while (j < values.size() && values[j] - values[i] <= 1e-10 * std::max(1., std::abs(values[i])));
        if (weight > best)
        {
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

void modal_step(const Vector& values, const Vector& gradient, const Vector& mode, double floor, double radius,
                Vector& numerator, Vector& p)
{
    const double climb = 2 * cblas_ddot(static_cast<int>(mode.size()), gradient.data(), 1, mode.data(), 1);

    for (size_t i = 0; i < gradient.size(); ++i)
        numerator[i] = climb * mode[i] - gradient[i];

    auto solve = [&](double shift) {
        for (size_t i = 0; i < p.size(); ++i)
            p[i] = numerator[i] / (std::max(floor, std::abs(values[i])) + shift);
        return checked_norm(p);
    };
    if (solve(0) > radius)
    {
        double lo = 0;
        double hi = checked_norm(numerator) / radius;
        for (int i = 0; i < 60; ++i)
        {
            double mid = std::midpoint(lo, hi);
            if (solve(mid) > radius)
            {
                lo = mid;
            }
            else
            {
                hi = mid;
            }
        }
        solve(hi);
    }
}
} // namespace internal

EigenvectorFollowing::EigenvectorFollowing(double displacement, double radius, double max_radius, double gradient_tol,
                                           double curvature_tol, int initial_mode)
    : h_(displacement), radius_(radius), max_radius_(max_radius), gradient_tol_(gradient_tol),
      curvature_tol_(curvature_tol), initial_mode_(initial_mode)
{
    for (double p : {h_, radius_, max_radius_, gradient_tol_, curvature_tol_})
    {
        if (!std::isfinite(p) || p <= 0)
            throw std::invalid_argument("Use positive finite search distances and tolerances");
    }
    if (radius > max_radius || initial_mode < 0)
        throw std::invalid_argument("Require radius <= max_radius and a nonnegative initial mode");
}

class EigenvectorFollowing::Step final : public Optimizer
{
    EigenvectorFollowing& search;
    Frame& frame;
    Frame trial;
    std::vector<size_t> axes;
    size_t n;
    int dim_; // n for BLAS and LAPACK; run() bounds it
    Vector base;
    Vector g, work, scratch, mode;
    Vector H, lapack, b, p, delta;
    double radius;

    void evaluate(Frame& f, Vector& gradient)
    {
        search.evaluate(f);
        const std::array cols{f.span(kAtom_fx), f.span(kAtom_fy), f.span(kAtom_fz)};
        for (size_t j = 0; j < n; ++j)
            gradient[j] = -cols[axes[j] % 3][axes[j] / 3];
    }
    void publish()
    {
        const auto copy = [&](const auto& columns) {
            for (auto key : columns)
                std::copy_n(trial.span(key).data(), frame.nlocal(), frame.span(key).data());
        };
        copy(positions);
        copy(forces);
        search.write_charges(frame);
        frame.meta.get(kEnergy) = trial.meta.get(kEnergy);
        frame.meta.get(kStress) = trial.meta.get(kStress);
    }
    bool advance()
    {
        cblas_dgemv(CblasColMajor, CblasTrans, dim_, dim_, 1, H.data(), dim_, g.data(), 1, 0, b.data(), 1);

        for (int retry = 0; retry < 24; ++retry)
        {
            internal::modal_step(search.spectrum_, b, mode, search.curvature_tol_, radius, scratch, p);
            cblas_dgemv(CblasColMajor, CblasNoTrans, dim_, dim_, 1, H.data(), dim_, p.data(), 1, 0, delta.data(), 1);
            bool moved = false;
            for (size_t j = 0; j < n; ++j)
            {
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
            cblas_dgemv(CblasColMajor, CblasNoTrans, dim_, dim_, 1, H.data(), dim_, scratch.data(), 1, 0, delta.data(),
                        1);
            for (size_t i = 0; i < n; ++i)
                scratch[i] = work[i] - g[i] - delta[i];
            double error = checked_norm(scratch) / std::max(search.gradient_norm_, checked_norm(delta));
            if (error > .5)
            {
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
        : search(owner), frame(input), trial(input), axes(std::move(free)), n(axes.size()), dim_(static_cast<int>(n)),
          base(n), g(n), work(n), scratch(n), mode(n), H(n * n), lapack(34 * n), b(n), p(n), delta(n),
          radius(search.radius_)
    {
    }
    [[nodiscard]] std::string name() const override { return "eigenvector_following"; }
    void build(const BuildContext& /*ctx*/) override
    {
        search.mode_.resize(n);
        search.spectrum_.resize(n);
        evaluate(trial, g);
        publish();
    }
    void launch(const LaunchContext& ctx) override
    {
        if (ctx.step && !advance())
        {
            ctx.runtime.loop.status->stop_requested = true;
            return;
        }
        // Richardson central differences of the physical gradient.
        for (size_t j = 0; j < n; ++j)
        {
            auto key = positions[axes[j] % 3];
            auto row = axes[j] / 3;
            double x = trial.span(key)[row];
            base[j] = x;
            double coarse = 0;
            for (double scale : {1., .5})
            {
                double h = search.h_ * scale;
                const StorageReal plus = x + h;
                const StorageReal minus = x - h;
                const double right = plus - x;
                const double left = x - minus;
                const double product = left * right;
                if (!(left > 0 && right > 0 && product > 0 && std::isfinite(product)) ||
                    (scale != 1 && product >= coarse))
                    throw std::domain_error("Unrepresentable Hessian displacement");
                trial.span(key)[row] = plus;
                evaluate(trial, scratch);
                trial.span(key)[row] = minus;
                evaluate(trial, work);
                // The unequal three-point stencil has leading error proportional to left*right.
                for (size_t i = 0; i < n; ++i)
                {
                    const double derivative =
                        (left * (scratch[i] - g[i]) / right + right * (g[i] - work[i]) / left) / (left + right);
                    H[j * n + i] = scale == 1 ? derivative
                                              : derivative + (derivative - H[j * n + i]) * product / (coarse - product);
                }
                coarse = product;
            }
            trial.span(key)[row] = x;
        }
        for (size_t j = 0; j < n; ++j)
        {
            for (size_t i = 0; i <= j; ++i)
            {
                double v = std::midpoint(H[j * n + i], H[i * n + j]);
                if (!std::isfinite(v))
                    throw std::domain_error("Nonfinite Hessian");
                H[j * n + i] = H[i * n + j] = v;
            }
        }
        // LAPACK replaces the symmetric Hessian by its column eigenvectors.
        auto& values = search.spectrum_;
        const int lwork = 34 * dim_;
        int info = 0;
        dsyev_("V", "U", &dim_, H.data(), &dim_, values.data(), lapack.data(), &lwork, &info);
        auto finite = [](double x) { return std::isfinite(x); };
        if (info || !std::ranges::all_of(values, finite) || !std::ranges::all_of(H, finite))
            throw std::domain_error("Invalid Hessian eigensystem");
        if (ctx.step == 0)
        {
            mode[search.initial_mode_] = 1;
        }
        else
        {
            cblas_dgemv(CblasColMajor, CblasTrans, dim_, dim_, 1, H.data(), dim_, search.mode_.data(), 1, 0,
                        mode.data(), 1);
            internal::track_mode(values, mode);
        }
        cblas_dgemv(CblasColMajor, CblasNoTrans, dim_, dim_, 1, H.data(), dim_, mode.data(), 1, 0, search.mode_.data(),
                    1);
        search.curvature_ = 0;
        for (size_t i = 0; i < n; ++i)
            search.curvature_ += values[i] * mode[i] * mode[i];
        search.gradient_norm_ = checked_norm(g);
    }
};
Verdict SaddleConverged::verdict(const LoopState& /*state*/)
{
    if (internal::saddle(search.gradient_norm(), search.gradient_tol_, search.curvature(), search.curvature_tol_,
                         search.spectrum()))
        return Verdict::Converged;
    return search.gradient_norm() == 0 ? Verdict::Stop : Verdict::Continue;
}

namespace
{
class SearchLoop final : public Driver<ATV::minimizer::Phase>
{
    void validate_components() const override {}

  public:
    BigInt run(Frame& frame, BigInt budget)
    {
        compile();
        setup_pass(frame);
        BigInt moves = 0;
        try
        {
            backend_->prepare_run();
            step_once(0);
            while (poll_criteria_(moves, frame, backend_->context()) == Verdict::Continue && moves < budget)
            {
                step_once(moves + 1);
                if (mutable_outer_status().stop_requested)
                    break;
                ++moves;
            }
        }
        catch (...)
        {
            teardown_pass();
            throw;
        }
        teardown_pass();
        return moves;
    }
};
} // namespace
BigInt EigenvectorFollowing::run(Frame& frame, BigInt max_iter)
{
    SaddleConverged criterion(*this);
    return run(frame, max_iter, criterion);
}

BigInt EigenvectorFollowing::run(Frame& frame, BigInt max_iter, SaddleConverged& criterion)
{
    if (&criterion.search != this)
        throw std::invalid_argument("SaddleConverged must observe this optimizer");
    auto axes = cpu::internal::free_axes(frame);
    const size_t n = axes.size();
    if (n > std::numeric_limits<int>::max() / 34)
        throw std::length_error("Too many free axes for LAPACK");
    if (max_iter < 0 || static_cast<size_t>(initial_mode_) >= n)
        throw std::invalid_argument("Set a nonnegative budget and a mode within the free axes");
    iterations_ = rejections_ = 0;
    converged_ = false;

    Session session(*this, frame);
    Step step(*this, frame, std::move(axes));
    SearchLoop loop;
    loop.set_units(units().name());
    loop.on(ATV::minimizer::Phase::search_direction).add_ref(step);
    loop.add_criterion_ref(criterion);
    iterations_ = loop.run(frame, max_iter);
    converged_ = loop.converged();
    session.close();
    return iterations_;
}
} // namespace ATV::cpu::path
