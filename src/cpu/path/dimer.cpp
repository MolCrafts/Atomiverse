/// @file src/cpu/path/dimer.cpp
#include "atomiverse/cpu/path/dimer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/cpu/minimize/internal/search_axes.h"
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

Dimer::Dimer(double delta, double dR, int max_rotations, double rot_tol, double f_tol, std::uint64_t seed)
    : delta_(delta), dR_(dR), max_rotations_(max_rotations), rot_tol_(rot_tol), f_tol_(f_tol), seed_(seed),
      sample_(std::make_shared<Sample>())
{
    ATV::path::internal::validate_steps(delta, dR, max_rotations);
    ATV::path::internal::validate_tolerances(f_tol, rot_tol);
    add_criterion(Saddle{sample_});
}

void Dimer::set_convergence(double f_tol, double rot_tol)
{
    ATV::path::internal::validate_tolerances(f_tol, rot_tol);
    f_tol_ = f_tol;
    rot_tol_ = rot_tol;
}

void Dimer::end_force_difference_(const Frame& mid, Frame& end, std::span<const std::size_t> axes,
                                  std::span<const double> mode, std::span<double> difference)
{
    const auto r = positions(mid);
    for (int sign : {1, -1})
    {
        auto x = positions(end);
        for (std::size_t j = 0; j < axes.size(); ++j)
        {
            const auto a = axes[j];
            x[a % 3][a / 3] = r[a % 3][a / 3] + sign * delta_ * mode[j];
        }
        evaluate(end);
        const auto force = forces(end);
        for (std::size_t j = 0; j < axes.size(); ++j)
        {
            const auto a = axes[j];
            const double f = force[a % 3][a / 3];
            difference[j] = sign == 1 ? f : difference[j] - f;
        }
    }
}

double Dimer::max_force() const { return sample_->force; }

BigInt Dimer::run(Frame& frame, BigInt max_iter)
{
    const int n = frame.nlocal();
    if (max_iter < 1 || n < 1)
        throw std::invalid_argument("Dimer: need atoms and a positive iteration budget");
    const auto axes = cpu::minimizer::internal::free_axes(frame);
    if (axes.empty())
        throw std::invalid_argument("Dimer: release at least one coordinate in atoms.fixed or fixed_axes");

    // Q selects free Cartesian columns. Probing R ± δQu and gathering QᵀΔF
    // gives -2δ QᵀHQ u to leading order, without forming either matrix.
    std::vector<double> mode(axes.size());
    std::vector<double> perpendicular(mode.size());
    std::vector<double> trial(mode.size());
    std::vector<double> work(mode.size());
    ATV::path::internal::initial_mode(mode, seed_, false);
    const auto modified_force = [&] {
        const auto force = forces(frame);
        for (std::size_t j = 0; j < axes.size(); ++j)
            work[j] = force[axes[j] % 3][axes[j] / 3];
        return internal::reflect_force(work, mode);
    };
    Session session(*this, frame);
    Frame end = frame;
    evaluate(frame);
    BigInt done = 0;
    for (BigInt it = 0; it < max_iter; ++it)
    {
        done = it + 1;
        // Henkelman & Jónsson, JCP 111, 7010 (1999). Always measure
        // the accepted mode, including after the last allowed rotation.
        end_force_difference_(frame, end, axes, mode, perpendicular);
        internal::DimerRotation rotation(mode, perpendicular, delta_);
        for (int rot = 0; rot < max_rotations_ && rotation.residual >= rot_tol_; ++rot)
        {
            // A tiny trial angle makes the fit singular even when the residual
            // exceeds tolerance. Probe the same plane at 1 - cos(2θ) = 1.
            const double trial_angle = rotation.trial_angle();
            const double angle = trial_angle == 0 ? std::numbers::pi / 4 : trial_angle;
            internal::rotate_mode(trial, mode, perpendicular, angle, rotation.residual);
            end_force_difference_(frame, end, axes, trial, work);
            const double c1 = -dot(work, trial) / (2 * delta_);
            internal::rotate_mode(mode, mode, perpendicular, rotation.minimum_angle(angle, c1), rotation.residual);
            end_force_difference_(frame, end, axes, mode, perpendicular);
            rotation = internal::DimerRotation(mode, perpendicular, delta_);
        }

        // Observed before the translation, at the midpoint of this mode.
        const double force = modified_force();
        *sample_ = {rotation, force, f_tol_, rot_tol_};
        measure(frame, it == 0, axes);
        if (judge(it, frame) != Verdict::Continue)
            break;
        if (force == 0)
            continue;
        const double step = ATV::path::internal::translation(dR_, force);
        auto r = positions(frame);
        for (std::size_t j = 0; j < axes.size(); ++j)
            r[axes[j] % 3][axes[j] / 3] += step / force * work[j];
        evaluate(frame);
        sample_->force = modified_force();
    }
    session.close();
    return done;
}

} // namespace ATV::cpu::path
