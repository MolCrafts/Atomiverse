/// @file src/cpu/path/string_method.cpp
#include "atomiverse/cpu/path/string_method.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"

namespace ATV {
namespace cpu {
namespace path {

namespace {

void muller_brown_force(cpu::Frame& f) {
    if (f.nlocal() != 1)
        throw std::invalid_argument("Müller–Brown requires one particle");
    constexpr double kA[4] = {-200.0, -100.0, -170.0, 15.0};
    constexpr double kAa[4] = {-1.0, -1.0, -6.5, 0.7};
    constexpr double kBb[4] = {0.0, 0.0, 11.0, 0.6};
    constexpr double kCc[4] = {-10.0, -10.0, -6.5, 0.7};
    constexpr double kX0[4] = {1.0, 0.0, -0.5, -1.0};
    constexpr double kY0[4] = {0.0, 0.5, 1.5, 1.0};
    const double x = f.span(kAtom_x)[0];
    const double y = f.span(kAtom_y)[0];
    double v = 0, dvdx = 0, dvdy = 0;
    for (int k = 0; k < 4; ++k) {
        const double dx = x - kX0[k];
        const double dy = y - kY0[k];
        const double e =
            kA[k]
            * std::exp(kAa[k] * dx * dx + kBb[k] * dx * dy + kCc[k] * dy * dy);
        v += e;
        dvdx += e * (2.0 * kAa[k] * dx + kBb[k] * dy);
        dvdy += e * (kBb[k] * dx + 2.0 * kCc[k] * dy);
    }
    f.meta.get(kEnergy) = v;
    f.span(kAtom_fx)[0] = -dvdx;
    f.span(kAtom_fy)[0] = -dvdy;
    f.span(kAtom_fz)[0] = 0;
}

void interpolate(cpu::Frame& f, const cpu::Frame& a, const cpu::Frame& b,
                 double t) {
    const int n = f.nlocal();
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_x)[i] =
            (1 - t) * a.span(kAtom_x)[i] + t * b.span(kAtom_x)[i];
        f.span(kAtom_y)[i] =
            (1 - t) * a.span(kAtom_y)[i] + t * b.span(kAtom_y)[i];
        f.span(kAtom_z)[i] =
            (1 - t) * a.span(kAtom_z)[i] + t * b.span(kAtom_z)[i];
    }
}

} // namespace

StringMethod::StringMethod(int n_images_, double step_, int max_iter_,
                           double f_tol_)
    : n_images(n_images_), step(step_), max_iter(max_iter_), f_tol(f_tol_) {
    validate_();
}

void StringMethod::validate_() const {
    if (n_images < 3)
        throw std::invalid_argument("StringMethod: n_images >= 3");
    if (!std::isfinite(step) || step <= 0)
        throw std::invalid_argument("StringMethod: finite step > 0");
    if (max_iter < 1 || !std::isfinite(f_tol) || f_tol < 0)
        throw std::invalid_argument(
            "StringMethod: max_iter >= 1 and finite f_tol >= 0");
}

void StringMethod::set_force_fn(ForceFn fn) { force_ = std::move(fn); }

void StringMethod::use_muller_brown() { force_ = muller_brown_force; }

double StringMethod::max_energy() const {
    if (!ready_)
        throw std::runtime_error("StringMethod: run first");
    double result = std::numeric_limits<double>::lowest();
    for (const auto& image : images_)
        result = std::max(result, double(image.meta.get(kEnergy)));
    return result;
}

double StringMethod::energy(int i) const {
    if (!ready_)
        throw std::runtime_error("StringMethod: run first");
    return images_.at(static_cast<size_t>(i)).meta.get(kEnergy);
}

void StringMethod::image(int i, cpu::Frame& out) const {
    if (!ready_)
        throw std::runtime_error("StringMethod: run first");
    out = images_.at(static_cast<size_t>(i));
}

void StringMethod::reparameterize_() {
    const int N = n_images;
    auto& s = arc_;
    for (int i = 1; i < N; ++i) {
        double d2 = 0;
        const int n = images_[0].nlocal();
        for (int a = 0; a < n; ++a) {
            const double dx =
                images_[i].span(kAtom_x)[a] - images_[i - 1].span(kAtom_x)[a];
            const double dy =
                images_[i].span(kAtom_y)[a] - images_[i - 1].span(kAtom_y)[a];
            const double dz =
                images_[i].span(kAtom_z)[a] - images_[i - 1].span(kAtom_z)[a];
            d2 += dx * dx + dy * dy + dz * dz;
        }
        s[static_cast<size_t>(i)] =
            s[static_cast<size_t>(i - 1)] + std::sqrt(d2);
    }
    const double L = s.back();
    if (!std::isfinite(L))
        throw std::runtime_error("StringMethod: nonfinite arc length");
    if (!(L > 0.0))
        return;
    int j = 0;
    for (int i = 1; i < N - 1; ++i) {
        const double target = L * (static_cast<double>(i) / (N - 1));
        while (j < N - 1 && s[static_cast<size_t>(j + 1)] < target)
            ++j;
        const double s0 = s[static_cast<size_t>(j)];
        const double s1 = s[static_cast<size_t>(j + 1)];
        const double t = (s1 > s0) ? (target - s0) / (s1 - s0) : 0.0;
        interpolate(scratch_[i], images_[j], images_[j + 1], t);
    }
    images_.swap(scratch_);
}

void StringMethod::evaluate_() {
    for (auto& image : images_) {
        // Missing output must never inherit an earlier evaluation.
        const double missing = std::numeric_limits<double>::quiet_NaN();
        image.meta.get(kEnergy) = missing;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            std::fill_n(image.span(key).data(), image.nlocal(), missing);
        force_(image);
        if (!std::isfinite(image.meta.get(kEnergy)))
            throw std::invalid_argument("StringMethod requires finite energy");
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            for (int a = 0; a < image.nlocal(); ++a)
                if (!std::isfinite(image.span(key)[a]))
                    throw std::invalid_argument(
                        "StringMethod requires finite forces fx, fy, fz");
    }
}

void StringMethod::evolve_once_() {
    const int N = n_images;
    double max_fperp = 0;
    evaluate_();

    // Endpoints fixed.
    for (int i = 1; i < N - 1; ++i) {
        // Tangent from finite difference of neighbors.
        const int n = images_[0].nlocal();
        auto& tau = tangent_;
        double tnorm = 0;
        for (int a = 0; a < n; ++a) {
            const double tx = images_[i + 1].span(kAtom_x)[a]
                              - images_[i - 1].span(kAtom_x)[a];
            const double ty = images_[i + 1].span(kAtom_y)[a]
                              - images_[i - 1].span(kAtom_y)[a];
            const double tz = images_[i + 1].span(kAtom_z)[a]
                              - images_[i - 1].span(kAtom_z)[a];
            tau[static_cast<size_t>(3 * a + 0)] = tx;
            tau[static_cast<size_t>(3 * a + 1)] = ty;
            tau[static_cast<size_t>(3 * a + 2)] = tz;
            tnorm += tx * tx + ty * ty + tz * tz;
        }
        tnorm = std::sqrt(tnorm);
        if (tnorm > 0) {
            for (double& v : tau)
                v /= tnorm;
        }
        // Project against the same evaluated band for every image.
        auto& im = images_[static_cast<size_t>(i)];
        double fdot = 0;
        for (int a = 0; a < n; ++a) {
            fdot +=
                im.span(kAtom_fx)[a] * tau[static_cast<size_t>(3 * a)]
                + im.span(kAtom_fy)[a] * tau[static_cast<size_t>(3 * a + 1)]
                + im.span(kAtom_fz)[a] * tau[static_cast<size_t>(3 * a + 2)];
        }
        double fperp2 = 0;
        for (int a = 0; a < n; ++a) {
            const double fpx =
                im.span(kAtom_fx)[a] - fdot * tau[static_cast<size_t>(3 * a)];
            const double fpy = im.span(kAtom_fy)[a]
                               - fdot * tau[static_cast<size_t>(3 * a + 1)];
            const double fpz = im.span(kAtom_fz)[a]
                               - fdot * tau[static_cast<size_t>(3 * a + 2)];
            fperp2 += fpx * fpx + fpy * fpy + fpz * fpz;
            tau[3 * a] = fpx;
            tau[3 * a + 1] = fpy;
            tau[3 * a + 2] = fpz;
        }
        const double norm = std::sqrt(fperp2);
        if (!std::isfinite(norm) || !std::isfinite(tnorm))
            throw std::runtime_error(
                "StringMethod: nonfinite projected update");
        max_fperp = std::max(max_fperp, norm);
        // Bound a steep step to half the local spacing (a quarter chord).
        const double scale =
            norm > 0 && tnorm > 0 ? std::min(step, 0.25 * tnorm / norm) : step;
        for (int a = 0; a < n; ++a) {
            scratch_[i].span(kAtom_x)[a] =
                im.span(kAtom_x)[a] + scale * tau[3 * a];
            scratch_[i].span(kAtom_y)[a] =
                im.span(kAtom_y)[a] + scale * tau[3 * a + 1];
            scratch_[i].span(kAtom_z)[a] =
                im.span(kAtom_z)[a] + scale * tau[3 * a + 2];
        }
    }
    images_.swap(scratch_);
    reparameterize_();
    converged_ = (max_fperp < f_tol);
}

int StringMethod::run(const cpu::Frame& start, const cpu::Frame& end) {
    ready_ = false;
    validate_();
    if (!force_)
        throw std::runtime_error("StringMethod: force function not set");
    const int n = start.nlocal();
    if (n <= 0 || n != end.nlocal() || n > std::numeric_limits<int>::max() / 3)
        throw std::invalid_argument(
            "StringMethod needs matching nonempty endpoints");
    for (const auto* f : {&start, &end})
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            for (int a = 0; a < n; ++a)
                if (!std::isfinite(f->span(key)[a]))
                    throw std::invalid_argument(
                        "StringMethod requires finite coordinates");
    images_.assign(n_images, start);
    images_.back() = end;
    for (int i = 1; i < n_images - 1; ++i)
        interpolate(images_[i], start, end,
                    static_cast<double>(i) / (n_images - 1));
    scratch_ = images_;
    arc_.assign(n_images, 0.);
    tangent_.resize(3 * n);
    converged_ = false;
    int updates = 0;
    while (updates < max_iter && !converged_) {
        evolve_once_();
        ++updates;
    }
    evaluate_();
    ready_ = true;
    return updates;
}

} // namespace path
} // namespace cpu
} // namespace ATV
