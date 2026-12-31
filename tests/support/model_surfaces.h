/// @file tests/support/model_surfaces.h
/// @brief Analytic model surfaces for the path algorithms, and the evaluator
///        that puts any function of a Frame in a driver's evaluator slot.
#pragma once

#include <cmath>
#include <functional>
#include <string>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/frame/frame.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_SURFACE_HD __host__ __device__
#else
#define ATV_SURFACE_HD
#endif

namespace atv_test
{

struct SurfaceSample
{
    double energy, fx, fy, fz;
};

ATV_SURFACE_HD inline SurfaceSample double_well(double x, double y, double z)
{
    const double d = std::fma(x, x, -1.0);
    return {d * d + 0.5 * (y * y + z * z), -4 * x * d, -y, -z};
}

#undef ATV_SURFACE_HD

/// Mueller and Brown, Theor. Chim. Acta 53, 75 (1979).
inline SurfaceSample muller_brown(double x, double y)
{
    constexpr double kA[4] = {-200.0, -100.0, -170.0, 15.0};
    constexpr double kAa[4] = {-1.0, -1.0, -6.5, 0.7};
    constexpr double kBb[4] = {0.0, 0.0, 11.0, 0.6};
    constexpr double kCc[4] = {-10.0, -10.0, -6.5, 0.7};
    constexpr double kX0[4] = {1.0, 0.0, -0.5, -1.0};
    constexpr double kY0[4] = {0.0, 0.5, 1.5, 1.0};
    double v = 0;
    double dvdx = 0;
    double dvdy = 0;
    for (int k = 0; k < 4; ++k)
    {
        const double dx = x - kX0[k];
        const double dy = y - kY0[k];
        const double e = kA[k] * std::exp(kAa[k] * dx * dx + kBb[k] * dx * dy + kCc[k] * dy * dy);
        v += e;
        dvdx += e * (2 * kAa[k] * dx + kBb[k] * dy);
        dvdy += e * (2 * kCc[k] * dy + kBb[k] * dx);
    }
    return {v, -dvdx, -dvdy, 0};
}

/// Writes energy and forces of a Frame that was zeroed before.
class FrameFunction : public ATV::cpu::Potential
{
  public:
    explicit FrameFunction(std::function<void(ATV::cpu::Frame&)> function) : function_(std::move(function)) {}
    [[nodiscard]] std::string name() const override { return "frame_function"; }
    void launch(const ATV::cpu::LaunchContext& ctx) override { function_(ctx.frame); }

  private:
    std::function<void(ATV::cpu::Frame&)> function_;
};

/// Independent particles, each on the same surface V(x, y).
inline FrameFunction muller_brown_surface()
{
    return FrameFunction{[](ATV::cpu::Frame& f) {
        const auto x = f.span(ATV::kAtom_x);
        const auto y = f.span(ATV::kAtom_y);
        const auto fx = f.span(ATV::kAtom_fx);
        const auto fy = f.span(ATV::kAtom_fy);
        double energy = 0;
        for (int i = 0; i < f.nlocal(); ++i)
        {
            const auto s = muller_brown(x[i], y[i]);
            energy += s.energy;
            fx[i] = s.fx;
            fy[i] = s.fy;
        }
        f.meta.get(ATV::kEnergy) += energy;
    }};
}

/// Sum of (x^2 - 1)^2 + (y^2 + z^2)/2 over all rows.
inline FrameFunction double_well_surface()
{
    return FrameFunction{[](ATV::cpu::Frame& f) {
        const auto x = f.span(ATV::kAtom_x);
        const auto y = f.span(ATV::kAtom_y);
        const auto z = f.span(ATV::kAtom_z);
        const auto fx = f.span(ATV::kAtom_fx);
        const auto fy = f.span(ATV::kAtom_fy);
        const auto fz = f.span(ATV::kAtom_fz);
        double energy = 0;
        for (int i = 0; i < f.nlocal(); ++i)
        {
            const auto s = double_well(x[i], y[i], z[i]);
            energy += s.energy;
            fx[i] = s.fx;
            fy[i] = s.fy;
            fz[i] = s.fz;
        }
        f.meta.get(ATV::kEnergy) += energy;
    }};
}

} // namespace atv_test
