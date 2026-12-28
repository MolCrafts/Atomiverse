/// @file src/cpu/path/dimer.cpp
#include "atomiverse/cpu/path/dimer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cpu/path/internal/dimer.h"

namespace ATV::cpu::path
{
namespace
{

double dot(std::span<const double> a, std::span<const double> b)
{
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

auto positions(auto& f) { return std::array{f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z)}; }

auto forces(Frame& f) { return std::array{f.span(kAtom_fx), f.span(kAtom_fy), f.span(kAtom_fz)}; }

} // namespace

namespace internal
{

DimerRotation::DimerRotation(std::span<const double> mode, std::span<double> difference, double delta) : DimerAngles()
{
    const double parallel = dot(difference, mode);
    curvature = -parallel / (2 * delta);
    for (std::size_t j = 0; j < mode.size(); ++j)
        difference[j] -= parallel * mode[j];
    residual = std::sqrt(dot(difference, difference));
    derivative = -residual / delta;
    if (!std::isfinite(curvature) || !std::isfinite(derivative))
        throw std::domain_error("Dimer: nonfinite rotation");
}

void rotate_mode(std::span<double> result, std::span<const double> mode, std::span<const double> perpendicular,
                 double angle, double residual)
{
    const double c = std::cos(angle);
    const double s = std::sin(angle) / residual;
    for (std::size_t j = 0; j < mode.size(); ++j)
        result[j] = c * mode[j] + s * perpendicular[j];
    ATV::path::internal::normalize_mode(result);
}

double reflect_force(std::span<double> force, std::span<const double> mode)
{
    const double twice_parallel = 2 * dot(force, mode);
    for (std::size_t j = 0; j < mode.size(); ++j)
        force[j] -= twice_parallel * mode[j];
    const double norm = std::sqrt(dot(force, force));
    if (!std::isfinite(norm))
        throw std::domain_error("Dimer: nonfinite modified force");
    return norm;
}

} // namespace internal

/// What the search measured at the midpoint.
struct Dimer::Sample
{
    ATV::path::internal::DimerAngles rotation{};
    double force = 0, f_tol = 0, rot_tol = 0;
};

class Dimer::Saddle final : public Criterion
{
  public:
    explicit Saddle(std::shared_ptr<const Sample> sample) : sample_(std::move(sample)) {}
    [[nodiscard]] std::string name() const override { return "dimer_saddle"; }
    void launch(const LaunchContext& /*ctx*/) override {}
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    Verdict verdict(const LoopState& /*state*/) override
    {
        return sample_->rotation.at_saddle(sample_->force, sample_->f_tol, sample_->rot_tol) ? Verdict::Converged
                                                                                             : Verdict::Continue;
    }

  private:
    std::shared_ptr<const Sample> sample_;
};

Dimer::Dimer(double delta_, double dR_, int max_rotations_, double rot_tol_, double f_tol_, std::uint64_t seed_)
    : delta(delta_), dR(dR_), max_rotations(max_rotations_), rot_tol(rot_tol_), f_tol(f_tol_), seed(seed_),
      sample_(std::make_shared<Sample>())
{
    ATV::path::internal::validate_search(*this);
    add_criterion(Saddle{sample_});
}

void Dimer::end_force_difference_(const Frame& mid, Frame& end, std::span<const double> mode,
                                  std::span<double> difference)
{
    const auto r = positions(mid);
    for (int sign : {1, -1})
    {
        auto x = positions(end);
        for (int axis = 0; axis < 3; ++axis)
        {
            for (int i = 0; i < mid.nlocal(); ++i)
                x[axis][i] = r[axis][i] + sign * delta * mode[3 * i + axis];
        }
        evaluate(end);
        auto force = forces(end);
        for (int axis = 0; axis < 3; ++axis)
        {
            for (int i = 0; i < mid.nlocal(); ++i)
            {
                auto& d = difference[3 * i + axis];
                d = sign == 1 ? force[axis][i] : d - force[axis][i];
            }
        }
    }
}

double Dimer::max_force() const { return sample_->force; }

int Dimer::run(Frame& frame, int max_iter)
{
    ATV::path::internal::validate_search(*this);
    const int n = frame.nlocal();
    if (max_iter < 1 || n < 1)
        throw std::invalid_argument("Dimer: need atoms and a positive iteration budget");
    if (cpu::minimizer::internal::mobile_count(frame, false))
    {
        throw std::invalid_argument("Dimer: atoms.fixed is not supported. Search with "
                                    "EigenvectorFollowing");
    }

    std::vector<double> mode(3ULL * n);
    std::vector<double> perpendicular(mode.size());
    std::vector<double> trial(mode.size());
    std::vector<double> work(mode.size());
    ATV::path::internal::initial_mode(mode, seed, false);
    const auto modified_force = [&] {
        const auto force = forces(frame);
        for (int axis = 0; axis < 3; ++axis)
        {
            for (int i = 0; i < n; ++i)
                work[3 * i + axis] = force[axis][i];
        }
        return internal::reflect_force(work, mode);
    };
    Session session(*this, frame);
    Frame end = frame;
    evaluate(frame);
    int done = 0;
    for (int it = 0; it < max_iter; ++it)
    {
        done = it + 1;
        // Henkelman & Jónsson, JCP 111, 7010 (1999). Always measure
        // the accepted mode, including after the last allowed rotation.
        end_force_difference_(frame, end, mode, perpendicular);
        internal::DimerRotation rotation(mode, perpendicular, delta);
        for (int rot = 0; rot < max_rotations && rotation.residual >= rot_tol; ++rot)
        {
            const double angle = rotation.trial_angle();
            if (angle == 0)
                break;
            internal::rotate_mode(trial, mode, perpendicular, angle, rotation.residual);
            end_force_difference_(frame, end, trial, work);
            const double c1 = -dot(work, trial) / (2 * delta);
            internal::rotate_mode(mode, mode, perpendicular, rotation.minimum_angle(angle, c1), rotation.residual);
            end_force_difference_(frame, end, mode, perpendicular);
            rotation = internal::DimerRotation(mode, perpendicular, delta);
        }

        // Observed before the translation, at the midpoint of this mode.
        const double force = modified_force();
        *sample_ = {rotation, force, f_tol, rot_tol};
        measure(frame, it == 0);
        if (judge(it, frame) != Verdict::Continue)
            break;
        if (force == 0)
            continue;
        const double step = ATV::path::internal::translation(dR, force);
        auto r = positions(frame);
        for (int axis = 0; axis < 3; ++axis)
        {
            for (int i = 0; i < n; ++i)
                r[axis][i] += step / force * work[3 * i + axis];
        }
        evaluate(frame);
        sample_->force = modified_force();
    }
    session.close();
    return done;
}

} // namespace ATV::cpu::path
