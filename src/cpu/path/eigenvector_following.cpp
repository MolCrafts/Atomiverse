#include "atomiverse/cpu/path/eigenvector_following.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cpu/path/internal/eigenvector_following.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_set>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::path {
namespace {
using internal::Vector;
constexpr std::array positions{kAtom_x, kAtom_y, kAtom_z};
constexpr std::array forces{kAtom_fx, kAtom_fy, kAtom_fz};

std::vector<size_t> free_axes(const Frame& f) {
    const auto mobile = cpu::minimizer::internal::mobile_count(f, false);
    TagIndex rows;
    std::vector<std::array<bool, 3>> frozen(f.nlocal());
    const auto tags = f.span(kAtom_tag);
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
    double result = xt::linalg::norm(v);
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
Vector track_mode(const Vector& values, Vector overlap) {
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
    return overlap;
}

Vector modal_step(const Vector& values, const Vector& gradient,
                  const Vector& mode, double floor, double radius) {
    const double climb = 2 * xt::linalg::dot(gradient, mode)();
    Vector numerator = gradient;
    for (size_t i = 0; i < gradient.size(); ++i)
        numerator[i] = climb * mode[i] - gradient[i];
    Vector p = gradient;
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
    return p;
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

BigInt EigenvectorFollowing::run(Frame& frame, BigInt max_iter) {
    const auto axes = free_axes(frame);
    const size_t n = axes.size();
    if (!evaluate_ || max_iter < 0 || static_cast<size_t>(initial_mode_) >= n)
        throw std::invalid_argument("Set a force function, nonnegative budget "
                                    "and a mode within the free axes");
    iterations_ = rejections_ = 0;
    converged_ = false;
    const auto ids = frame.span(kAtom_tag);
    const std::vector<TagInt> tags(ids.data(), ids.data() + frame.nlocal());
    Frame trial = frame;
    const double missing = std::numeric_limits<double>::quiet_NaN();
    std::vector<StorageReal> coordinates(3 * tags.size());
    auto evaluate = [&](Frame& f, Vector& gradient) {
        for (auto key : forces)
            std::fill_n(f.span(key).data(), f.nlocal(), missing);
        f.meta.get(kEnergy) = missing;
        for (size_t d = 0; d < 3; ++d)
            std::copy_n(f.span(positions[d]).data(), tags.size(),
                        coordinates.data() + d * tags.size());
        evaluate_(f);
        if (f.nlocal() != static_cast<int>(tags.size())
            || (!std::equal(tags.begin(), tags.end(), f.span(kAtom_tag).data())
                && !f.restore_import_order(tags.data(), f.nlocal())))
            throw std::domain_error("Evaluator changed atom identities");
        for (size_t d = 0; d < 3; ++d)
            if (!std::equal(coordinates.data() + d * tags.size(),
                            coordinates.data() + (d + 1) * tags.size(),
                            f.span(positions[d]).data()))
                throw std::domain_error("Evaluator moved atoms");
        for (auto key : {kAtom_type, kAtom_atomic_number}) {
            const bool present = frame.has("atoms", key.key);
            if (present != f.has("atoms", key.key)
                || (present
                    && !std::equal(frame.span(key).data(),
                                   frame.span(key).data() + tags.size(),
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
    };
    for (auto key : positions)
        for (int i = 0; i < frame.nlocal(); ++i)
            if (!std::isfinite(frame.span(key)[i]))
                throw std::domain_error("Nonfinite position");
    Vector g = xt::zeros<double>({n}), work = g, previous = g, scratch = g;
    evaluate(trial, g);
    frame = trial;
    double radius = radius_;
    xt::xtensor<double, 2, xt::layout_type::column_major> H =
        xt::zeros<double>({n, n});
    while (true) {
        // Richardson central differences of the physical gradient.
        for (size_t j = 0; j < n; ++j) {
            auto key = positions[axes[j] % 3];
            auto row = axes[j] / 3;
            double x = frame.span(key)[row];
            for (double scale : {1., .5}) {
                double h = h_ * scale;
                for (int sign : {1, -1}) {
                    StorageReal probe = x + sign * h;
                    if (!std::isfinite(probe) || probe == x)
                        throw std::domain_error(
                            "Unrepresentable Hessian displacement");
                    trial.span(key)[row] = probe;
                    evaluate(trial, work);
                    if (sign == 1)
                        scratch = work;
                }
                for (size_t i = 0; i < n; ++i) {
                    const double derivative = (scratch[i] - work[i]) / (2 * h);
                    H(i, j) = scale == 1 ? derivative
                                         : (4 * derivative - H(i, j)) / 3;
                }
            }
            trial.span(key)[row] = x;
        }
        for (size_t j = 0; j < n; ++j)
            for (size_t i = 0; i <= j; ++i) {
                double v = std::midpoint(H(i, j), H(j, i));
                if (!std::isfinite(v))
                    throw std::domain_error("Nonfinite Hessian");
                H(i, j) = H(j, i) = v;
            }
        auto [values, U] = xt::linalg::eigh(H);
        if (!xt::all(xt::isfinite(values)) || !xt::all(xt::isfinite(U)))
            throw std::domain_error("Nonfinite Hessian eigensystem");
        Vector mode = xt::zeros<double>({n});
        if (iterations_ == 0)
            mode[initial_mode_] = 1;
        else
            mode = internal::track_mode(
                values, xt::linalg::dot(xt::transpose(U), previous));
        previous = xt::linalg::dot(U, mode);
        mode_.assign(previous.begin(), previous.end());
        spectrum_.assign(values.begin(), values.end());
        curvature_ = xt::sum(values * mode * mode)();
        gradient_norm_ = checked_norm(g);
        converged_ = internal::saddle(gradient_norm_, gradient_tol_, curvature_,
                                      curvature_tol_, spectrum_);
        if (converged_ || iterations_ == max_iter || gradient_norm_ == 0)
            break;
        Vector b = xt::linalg::dot(xt::transpose(U), g);
        bool accepted = false;
        for (int retry = 0; retry < 24; ++retry) {
            auto p =
                internal::modal_step(values, b, mode, curvature_tol_, radius);
            Vector step = xt::linalg::dot(U, p);
            bool moved = false;
            for (size_t j = 0; j < n; ++j) {
                auto key = positions[axes[j] % 3];
                auto row = axes[j] / 3;
                double x = frame.span(key)[row];
                StorageReal y = x + step[j];
                if (!std::isfinite(y))
                    throw std::domain_error("Nonfinite trial coordinate");
                moved |= y != x;
                trial.span(key)[row] = y;
            }
            if (!moved)
                break;
            evaluate(trial, work);
            for (size_t i = 0; i < n; ++i)
                scratch[i] = values[i] * p[i];
            Vector change = xt::linalg::dot(U, scratch);
            for (size_t i = 0; i < n; ++i)
                scratch[i] = work[i] - g[i] - change[i];
            double error = checked_norm(scratch)
                           / std::max(gradient_norm_, checked_norm(change));
            if (error > .5) {
                ++rejections_;
                radius *= .5;
                continue;
            }
            if (error < .1 && checked_norm(p) >= .95 * radius)
                radius = std::min(max_radius_, 2 * radius);
            frame = trial;
            g = work;
            ++iterations_;
            accepted = true;
            break;
        }
        if (!accepted)
            break;
    }
    return iterations_;
}
} // namespace ATV::cpu::path
