/// @file src/cpu/path/irc.cpp
#include "atomiverse/cpu/path/irc.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "internal/muller_brown.h"

namespace ATV {
namespace cpu {
namespace path {

Irc::Irc(double step_, BigInt max_steps_, double f_tol_, double kick_)
    : step(step_), max_steps(max_steps_), f_tol(f_tol_), kick(kick_) {
    validate_();
}

void Irc::validate_() const {
    for (double v : {step, f_tol, kick})
        if (!std::isfinite(v) || v <= 0)
            throw std::invalid_argument(
                "Irc: step, f_tol and kick must be finite and positive");
    if (max_steps < 1 || max_steps >= std::numeric_limits<int>::max())
        throw std::invalid_argument(
            "Irc: max_steps must be positive and below INT_MAX");
}

void Irc::set_force_fn(ForceFn fn) { force_ = std::move(fn); }
void Irc::use_muller_brown() { force_ = internal::muller_brown_force; }

const Irc::Result& Irc::result_() const {
    if (!result_data_)
        throw std::runtime_error("Irc: run first");
    return *result_data_;
}

void Irc::image_(const Branch& branch, BigInt i, cpu::Frame& out) const {
    const auto energy = branch.energies.at(static_cast<size_t>(i));
    out = result_().saddle;
    out.meta.get(kEnergy) = energy;
    for (int a = 0; a < out.nlocal(); ++a) {
        const auto& sample = branch.samples[i * out.nlocal() + a];
        int j = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            out.span(key)[a] = sample[j++];
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            out.span(key)[a] = sample[j++];
    }
}

void Irc::branch_(cpu::Frame f, double mx, double my, Branch& branch) const {
    const size_t count = max_steps + 1;
    const int n = f.nlocal();
    if (count > branch.samples.max_size() / n)
        throw std::invalid_argument("Irc: history too large");
    branch.energies.reserve(count);
    branch.samples.reserve(count * n);
    f.span(kAtom_x)[0] += kick * mx;
    f.span(kAtom_y)[0] += kick * my;
    const double missing = std::numeric_limits<double>::quiet_NaN();
    for (BigInt s = 0;; ++s) {
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            if (!std::isfinite(f.span(key)[0]))
                throw std::invalid_argument("Irc: nonfinite coordinate");
        f.meta.get(kEnergy) = missing;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            std::fill_n(f.span(key).data(), n, missing);
        force_(f);
        if (f.nlocal() != n || !std::isfinite(f.meta.get(kEnergy)))
            throw std::invalid_argument(
                "Irc: evaluator must preserve rows and set finite energy");
        branch.energies.push_back(f.meta.get(kEnergy));
        for (int a = 0; a < n; ++a) {
            auto& sample = branch.samples.emplace_back();
            sample = {f.span(kAtom_x)[a],  f.span(kAtom_y)[a],
                      f.span(kAtom_z)[a],  f.span(kAtom_fx)[a],
                      f.span(kAtom_fy)[a], f.span(kAtom_fz)[a]};
            for (double value : sample)
                if (!std::isfinite(value))
                    throw std::invalid_argument(
                        "Irc: expected finite coordinates and forces");
        }
        const auto& point = branch.samples[s * n];
        const double fx = point[3], fy = point[4], fz = point[5];
        const double fn = std::hypot(fx, fy, fz);
        if (!std::isfinite(fn))
            throw std::invalid_argument("Irc: nonfinite force norm");
        branch.converged = fn < f_tol;
        if (branch.converged || s == max_steps)
            return;
        f.span(kAtom_x)[0] += step * (fx / fn);
        f.span(kAtom_y)[0] += step * (fy / fn);
        f.span(kAtom_z)[0] += step * (fz / fn);
    }
}

void Irc::run(const cpu::Frame& saddle, double mode_x, double mode_y) {
    validate_();
    if (!force_)
        throw std::runtime_error("Irc: force function not set");
    if (saddle.nlocal() < 1)
        throw std::invalid_argument("Irc: empty saddle");
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        for (int a = 0; a < saddle.nlocal(); ++a)
            if (!std::isfinite(saddle.span(key)[a]))
                throw std::invalid_argument("Irc: nonfinite saddle");
    const double scale = std::max(std::abs(mode_x), std::abs(mode_y));
    if (!std::isfinite(mode_x) || !std::isfinite(mode_y) || scale == 0)
        throw std::invalid_argument("Irc: finite nonzero mode required");
    mode_x /= scale;
    mode_y /= scale;
    const double norm = std::hypot(mode_x, mode_y);
    auto next = std::make_shared<Result>();
    next->saddle = saddle;
    branch_(saddle, mode_x / norm, mode_y / norm, next->forward);
    branch_(saddle, -mode_x / norm, -mode_y / norm, next->backward);
    result_data_ = std::move(next);
}

} // namespace path
} // namespace cpu
} // namespace ATV
