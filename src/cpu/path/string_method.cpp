/// @file src/cpu/path/string_method.cpp
#include "atomiverse/cpu/path/string_method.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/path/internal/string_surface.h"

namespace ATV {
namespace cpu {
namespace path {
using ATV::path::internal::CompensatedSum;

namespace {

void muller_brown_force(cpu::Frame& f) {
    if (f.nlocal() != 1)
        throw std::invalid_argument("Müller–Brown requires one particle");
    const auto value = ATV::path::internal::muller_brown(f.span(kAtom_x)[0],
                                                         f.span(kAtom_y)[0]);
    f.meta.get(kEnergy) = value.energy;
    f.span(kAtom_fx)[0] = value.fx;
    f.span(kAtom_fy)[0] = value.fy;
    f.span(kAtom_fz)[0] = value.fz;
}

void interpolate(cpu::Frame& f, const cpu::Frame& a, const cpu::Frame& b,
                 double t) {
    const int n = f.nlocal();
    for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
        auto out = f.span(key);
        const auto left = a.span(key), right = b.span(key);
        for (int i = 0; i < n; ++i)
            out[i] = std::fma(1 - t, left[i], t * right[i]);
    }
}

} // namespace

StringMethod::StringMethod(int n_images_, double step_, BigInt max_iter_,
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

void StringMethod::set_force_fn(ForceFn fn) {
    double_well_ = false;
    force_ = std::move(fn);
}

void StringMethod::use_muller_brown() { set_force_fn(muller_brown_force); }

void StringMethod::use_double_well(double coupling) {
    if (!std::isfinite(coupling) || coupling < 0)
        throw std::invalid_argument(
            "StringMethod: coupling must be finite and nonnegative");
    coupling_ = coupling;
    force_ = {};
    double_well_ = true;
}

std::vector<double> StringMethod::projected_force(int i) const {
    if (!ready_)
        throw std::runtime_error("StringMethod: run first");
    if (i < 1 || static_cast<size_t>(i) > projections_.size())
        throw std::out_of_range("StringMethod: expected interior image");
    return projections_[i - 1];
}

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
    CompensatedSum length{};
    for (int i = 1; i < N; ++i) {
        const auto& cur = evolved_[i];
        const auto& prev = evolved_[i - 1];
        CompensatedSum d2{};
        const int n = images_[0].nlocal();
        for (int a = 0; a < n; ++a) {
            const double dx = cur[a] - prev[a];
            const double dy = cur[n + a] - prev[n + a];
            const double dz = cur[2 * n + a] - prev[2 * n + a];
            d2 += std::fma(dz, dz, std::fma(dy, dy, std::fma(dx, dx, 0.0)));
        }
        length += std::sqrt(d2.high);
        s[i] = length.high;
    }
    const double L = s.back();
    if (!std::isfinite(L))
        throw std::runtime_error("StringMethod: nonfinite arc length");
    const int n = images_[0].nlocal();
    int j = 0;
    for (int i = 1; i < N - 1; ++i) {
        const double target = L * (static_cast<double>(i) / (N - 1));
        while (j < N - 1 && s[static_cast<size_t>(j + 1)] < target)
            ++j;
        const double s0 = s[static_cast<size_t>(j)];
        const double s1 = s[static_cast<size_t>(j + 1)];
        const double t = (s1 > s0) ? (target - s0) / (s1 - s0) : 0.0;
        // On a collapsed band keep the evolved positions.
        const auto& left = evolved_[L > 0 ? j : i];
        const auto& right = evolved_[j + 1];
        int offset = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
            auto out = images_[i].span(key);
            for (int a = 0; a < n; ++a)
                out[a] =
                    std::fma(1 - t, left[offset + a], t * right[offset + a]);
            offset += n;
        }
    }
}

void StringMethod::evaluate_() {
    if (double_well_) {
        const int n = images_.front().nlocal();
        bool invalid = false;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)                                      \
    reduction(|| : invalid) if (images_.size() * n >= 16384)
#endif
        for (auto& image : images_) {
            const auto x = image.span(kAtom_x), y = image.span(kAtom_y),
                       z = image.span(kAtom_z);
            auto fx = image.span(kAtom_fx), fy = image.span(kAtom_fy),
                 fz = image.span(kAtom_fz);
            double energy = 0;
            for (int a = 0; a < n; ++a) {
                const auto value = ATV::path::internal::double_well(
                    x.data(), y.data(), z.data(), a, n, coupling_);
                energy += value.energy;
                fx[a] = value.fx;
                fy[a] = value.fy;
                fz[a] = value.fz;
            }
            image.meta.get(kEnergy) = energy;
            // Each term is nonnegative and grows faster than its derivative.
            invalid |= !std::isfinite(image.meta.get(kEnergy));
        }
        if (invalid)
            throw std::invalid_argument(
                "StringMethod requires finite double-well energy");
        return;
    }

    for (auto& image : images_) {
        // Missing output must never inherit an earlier evaluation.
        const double missing = std::numeric_limits<double>::quiet_NaN();
        image.meta.get(kEnergy) = missing;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            std::fill_n(image.span(key).data(), image.nlocal(), missing);
        force_(image);
        if (!std::isfinite(image.meta.get(kEnergy)))
            throw std::invalid_argument("StringMethod requires finite energy");
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz}) {
            const auto values = image.span(key);
            for (int a = 0; a < image.nlocal(); ++a)
                if (!std::isfinite(values[a]))
                    throw std::invalid_argument(
                        "StringMethod requires finite forces fx, fy, fz");
        }
    }
}

void StringMethod::evolve_once_() {
    const int N = n_images;
    double max_fperp = 0;
    evaluate_();

    // Frame::block binds resolution state even on a const lookup. Resolve
    // shared neighbor columns once before workers read the same image.
    const int n = images_.front().nlocal();
    for (int i = 0; i < N; ++i) {
        const auto& image = images_[i];
        positions_[i] = {image.span(kAtom_x).data(), image.span(kAtom_y).data(),
                         image.span(kAtom_z).data()};
    }
    bool invalid = false;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max : max_fperp)           \
    reduction(|| : invalid) if (images_.size() * n >= 16384)
#endif
    for (int i = 1; i < N - 1; ++i) {
        // Tangent from finite difference of neighbors.
        auto& tau = projections_[i - 1];
        const auto [next_x, next_y, next_z] = positions_[i + 1];
        const auto [prev_x, prev_y, prev_z] = positions_[i - 1];
        CompensatedSum chord2{};
        for (int a = 0; a < n; ++a) {
            const double tx = next_x[a] - prev_x[a];
            const double ty = next_y[a] - prev_y[a];
            const double tz = next_z[a] - prev_z[a];
            tau[static_cast<size_t>(3 * a + 0)] = tx;
            tau[static_cast<size_t>(3 * a + 1)] = ty;
            tau[static_cast<size_t>(3 * a + 2)] = tz;
            chord2 += std::fma(tz, tz, std::fma(ty, ty, std::fma(tx, tx, 0.0)));
        }
        // Project against the same evaluated band for every image.
        auto& im = images_[static_cast<size_t>(i)];
        auto force_fx = im.span(kAtom_fx);
        auto force_fy = im.span(kAtom_fy);
        auto force_fz = im.span(kAtom_fz);
        const auto [pos_x, pos_y, pos_z] = positions_[i];
        CompensatedSum dot{};
        for (int a = 0; a < n; ++a) {
            dot += std::fma(force_fz[a], tau[3 * a + 2],
                            std::fma(force_fy[a], tau[3 * a + 1],
                                     std::fma(force_fx[a], tau[3 * a], 0.0)));
        }
        const double fdot = chord2.high > 0 ? dot.high / chord2.high : 0;
        const double tnorm = std::sqrt(chord2.high);
        double fperp2 = 0;
        for (int a = 0; a < n; ++a) {
            const double fpx = std::fma(-fdot, tau[3 * a + 0], force_fx[a]);
            const double fpy = std::fma(-fdot, tau[3 * a + 1], force_fy[a]);
            const double fpz = std::fma(-fdot, tau[3 * a + 2], force_fz[a]);
            fperp2 +=
                std::fma(fpz, fpz, std::fma(fpy, fpy, std::fma(fpx, fpx, 0.0)));
            tau[3 * a] = fpx;
            tau[3 * a + 1] = fpy;
            tau[3 * a + 2] = fpz;
        }
        const double norm = std::sqrt(fperp2);
        if (!std::isfinite(norm) || !std::isfinite(tnorm))
            invalid = true;
        max_fperp = std::max(max_fperp, norm);
        // Bound a steep step to half the local spacing (a quarter chord).
        const double scale =
            norm > 0 && tnorm > 0 ? std::min(step, 0.25 * tnorm / norm) : step;
        for (int a = 0; a < n; ++a) {
            evolved_[i][a] = std::fma(scale, tau[3 * a], pos_x[a]);
            evolved_[i][n + a] = std::fma(scale, tau[3 * a + 1], pos_y[a]);
            evolved_[i][2 * n + a] = std::fma(scale, tau[3 * a + 2], pos_z[a]);
        }
    }
    if (invalid)
        throw std::runtime_error("StringMethod: nonfinite projected update");
    reparameterize_();
    converged_ = (max_fperp < f_tol);
}

void StringMethod::validate_endpoints_(const cpu::Frame& start,
                                       const cpu::Frame& end) {
    ready_ = false;
    validate_();
    if (!force_ && !double_well_)
        throw std::runtime_error("StringMethod: force function not set");
    const int n = start.nlocal();
    if (n <= 0 || n != end.nlocal() || n > std::numeric_limits<int>::max() / 3)
        throw std::invalid_argument(
            "StringMethod needs matching nonempty endpoints");
    for (const auto* f : {&start, &end})
        for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
            const auto values = f->span(key);
            for (int a = 0; a < n; ++a)
                if (!std::isfinite(values[a]))
                    throw std::invalid_argument(
                        "StringMethod requires finite coordinates");
        }
}
BigInt StringMethod::run(const cpu::Frame& start, const cpu::Frame& end) {
    validate_endpoints_(start, end);
    images_.assign(n_images, start);
    images_.back() = end;
    const int n = start.nlocal();
    for (int i = 1; i < n_images - 1; ++i)
        interpolate(images_[i], start, end,
                    static_cast<double>(i) / (n_images - 1));
    // Redistribution needs only the evolved coordinates, never a second
    // copy of the topology and all other Frame columns.
    positions_.resize(n_images);
    evolved_.resize(n_images);
    for (auto& xyz : evolved_)
        xyz.resize(3 * n);
    for (int i : {0, n_images - 1}) {
        auto out = evolved_[i].begin();
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            out = std::copy_n(images_[i].span(key).data(), n, out);
    }
    arc_.assign(n_images, 0.);
    projections_.resize(n_images - 2);
    for (auto& values : projections_)
        values.resize(3 * n);
    converged_ = false;
    BigInt updates = 0;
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
