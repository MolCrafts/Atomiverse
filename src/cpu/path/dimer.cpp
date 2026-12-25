/// @file src/cpu/path/dimer.cpp
#include "atomiverse/cpu/path/dimer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/path/internal/dimer.h"

namespace ATV::cpu::path {
namespace {

double dot(std::span<const double> a, std::span<const double> b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

void normalize(std::span<double> mode) {
    const double length = std::sqrt(dot(mode, mode));
    if (!(length > 0) || !std::isfinite(length))
        throw std::domain_error("Dimer: invalid mode norm");
    for (double& v : mode)
        v /= length;
}

auto positions(auto& f) {
    return std::array{f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z)};
}

auto forces(Frame& f) {
    return std::array{f.span(kAtom_fx), f.span(kAtom_fy), f.span(kAtom_fz)};
}

} // namespace

namespace internal {

DimerRotation::DimerRotation(std::span<const double> mode,
                             std::span<double> difference, double delta) {
    const double parallel = dot(difference, mode);
    curvature = -parallel / (2 * delta);
    for (std::size_t j = 0; j < mode.size(); ++j)
        difference[j] -= parallel * mode[j];
    residual = std::sqrt(dot(difference, difference));
    derivative = -residual / delta;
    if (!std::isfinite(curvature) || !std::isfinite(derivative))
        throw std::domain_error("Dimer: nonfinite rotation");
}

void rotate_mode(std::span<double> result, std::span<const double> mode,
                 std::span<const double> perpendicular, double angle,
                 double residual) {
    const double c = std::cos(angle), s = std::sin(angle) / residual;
    for (std::size_t j = 0; j < mode.size(); ++j)
        result[j] = c * mode[j] + s * perpendicular[j];
    normalize(result);
}

double reflect_force(std::span<double> force, std::span<const double> mode) {
    const double twice_parallel = 2 * dot(force, mode);
    for (std::size_t j = 0; j < mode.size(); ++j)
        force[j] -= twice_parallel * mode[j];
    const double norm = std::sqrt(dot(force, force));
    if (!std::isfinite(norm))
        throw std::domain_error("Dimer: nonfinite modified force");
    return norm;
}

} // namespace internal

Dimer::Dimer(double delta_, double dR_, int max_rotations_, double rot_tol_,
             double f_tol_, std::uint64_t seed_)
    : delta(delta_), dR(dR_), max_rotations(max_rotations_), rot_tol(rot_tol_),
      f_tol(f_tol_), seed(seed_) {
    validate_();
}

void Dimer::validate_() const {
    ATV::path::internal::validate_search(delta, dR, rot_tol, f_tol,
                                         max_rotations);
}

void Dimer::set_force_fn(ForceFn fn) {
    force_fn_ = std::move(fn);
    use_test_pot_ = false;
}

void Dimer::use_inverted_harmonic(double kx, double ky) {
    if (!(kx > 0.0) || !(ky > 0.0) || !std::isfinite(kx) || !std::isfinite(ky))
        throw std::invalid_argument(
            "Dimer: kx, ky must be positive and finite");
    kx_ = kx;
    ky_ = ky;
    use_test_pot_ = true;
    force_fn_ = nullptr;
}

void Dimer::eval_force_(Frame& f, std::span<const TagInt> tags) {
    const auto r = positions(f);
    const auto force = forces(f);
    for (int axis = 0; axis < 3; ++axis) {
        for (int i = 0; i < f.nlocal(); ++i)
            if (!std::isfinite(r[axis][i]))
                throw std::domain_error("Dimer: nonfinite position");
        std::fill_n(force[axis].data(), f.nlocal(), 0.0);
    }
    f.meta.get(kEnergy) = 0;
    if (use_test_pot_) {
        double e = 0;
        for (int i = 0; i < f.nlocal(); ++i) {
            const double x = r[0][i], y = r[1][i];
            force[0][i] = -kx_ * x;
            force[1][i] = ky_ * y;
            e += 0.5 * (kx_ * x * x - ky_ * y * y);
        }
        f.meta.get(kEnergy) = e;
    } else {
        if (!force_fn_)
            throw std::runtime_error(
                "Dimer: set_force_fn or use_inverted_harmonic before run");
        force_fn_(f);
        if (f.nlocal() != static_cast<int>(tags.size())
            || (!std::equal(tags.begin(), tags.end(), f.span(kAtom_tag).data())
                && !f.restore_import_order(tags.data(), f.nlocal())))
            throw std::domain_error("Dimer: evaluator changed atom identities");
    }
    if (!std::isfinite(f.meta.get(kEnergy)))
        throw std::domain_error("Dimer: nonfinite energy");
    for (auto col : forces(f))
        for (int i = 0; i < f.nlocal(); ++i)
            if (!std::isfinite(col[i]))
                throw std::domain_error("Dimer: nonfinite force");
}

void Dimer::end_force_difference_(const Frame& mid, Frame& end,
                                  std::span<const double> mode,
                                  std::span<double> difference) {
    const auto r = positions(mid);
    for (int sign : {1, -1}) {
        auto x = positions(end);
        for (int axis = 0; axis < 3; ++axis)
            for (int i = 0; i < mid.nlocal(); ++i)
                x[axis][i] = r[axis][i] + sign * delta * mode[3 * i + axis];
        eval_force_(end, {mid.span(kAtom_tag).data(),
                          static_cast<std::size_t>(mid.nlocal())});
        auto force = forces(end);
        for (int axis = 0; axis < 3; ++axis)
            for (int i = 0; i < mid.nlocal(); ++i) {
                auto& d = difference[3 * i + axis];
                d = sign == 1 ? force[axis][i] : d - force[axis][i];
            }
    }
}

int Dimer::run(Frame& frame, int max_iter) {
    converged_ = false;
    validate_();
    const int n = frame.nlocal();
    if (max_iter < 1 || n < 1)
        throw std::invalid_argument(
            "Dimer: need atoms and a positive iteration budget");

    std::vector<double> mode(3ULL * n), perpendicular(mode.size()),
        trial(mode.size()), work(mode.size());
    ATV::path::internal::initial_mode(mode, n, seed, use_test_pot_);
    const auto ids = frame.span(kAtom_tag);
    const std::vector<TagInt> tags(ids.data(), ids.data() + n);
    const auto modified_force = [&] {
        const auto force = forces(frame);
        for (int axis = 0; axis < 3; ++axis)
            for (int i = 0; i < n; ++i)
                work[3 * i + axis] = force[axis][i];
        return internal::reflect_force(work, mode);
    };
    Frame end = frame;
    eval_force_(frame, tags);
    for (int it = 0; it < max_iter; ++it) {
        // Henkelman & Jónsson, JCP 111, 7010 (1999). Always measure
        // the accepted mode, including after the last allowed rotation.
        end_force_difference_(frame, end, mode, perpendicular);
        internal::DimerRotation rotation(mode, perpendicular, delta);
        for (int rot = 0; rot < max_rotations && rotation.residual >= rot_tol;
             ++rot) {
            const double angle = rotation.trial_angle();
            if (angle == 0)
                break;
            internal::rotate_mode(trial, mode, perpendicular, angle,
                                  rotation.residual);
            end_force_difference_(frame, end, trial, work);
            const double c1 = -dot(work, trial) / (2 * delta);
            internal::rotate_mode(mode, mode, perpendicular,
                                  rotation.minimum_angle(angle, c1),
                                  rotation.residual);
            end_force_difference_(frame, end, mode, perpendicular);
            rotation = internal::DimerRotation(mode, perpendicular, delta);
        }

        f_mod_ = modified_force();
        converged_ = rotation.at_saddle(f_mod_, f_tol, rot_tol);
        if (converged_)
            return it + 1;
        if (f_mod_ == 0)
            continue;
        const double step = ATV::path::internal::translation(dR, f_mod_);
        auto r = positions(frame);
        for (int axis = 0; axis < 3; ++axis)
            for (int i = 0; i < n; ++i)
                r[axis][i] += step / f_mod_ * work[3 * i + axis];
        eval_force_(frame, tags);
    }
    f_mod_ = modified_force();
    return max_iter;
}

} // namespace ATV::cpu::path
