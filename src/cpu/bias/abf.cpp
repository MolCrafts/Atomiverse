/// @file cpu/bias/abf.cpp
#include "atomiverse/cpu/bias/abf.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "compact.h"

namespace ATV::cpu::bias
{
ABF::ABF(DistanceCV cv, double lower, double upper, int bins, double temperature, BigInt full_samples)
    : cv_(cv), lower_(lower), upper_(upper), width_(0), bins_(bins), temperature_(temperature),
      full_samples_(full_samples)
{
    if (!std::isfinite(lower) || !std::isfinite(upper) || lower < 0 || upper <= lower || bins < 1 ||
        !std::isfinite(temperature) || temperature <= 0 || full_samples < 1)
        throw std::invalid_argument(
            "ABF: require finite 0 <= lower < upper and positive bins, temperature and full_samples");
    width_ = (upper - lower) / bins;
    if (width_ <= 0 || lower + width_ == lower || upper - width_ == upper)
        throw std::invalid_argument("ABF: bin width is too small to resolve");
}

void ABF::build(const BuildContext& ctx)
{
    if (owner_)
        throw std::runtime_error("ABF: use a separate bias per live driver");
    if (ctx.runtime.mpi_size > 1 || ctx.runtime.md.respa)
        throw std::invalid_argument("ABF: use single-rank Verlet MD without rRESPA");
    twice_kt_ = 2 * ctx.runtime.units.thermal_energy(temperature_);
    if (!std::isfinite(twice_kt_) || twice_kt_ <= 0)
        throw std::invalid_argument("ABF: require finite positive thermal energy");
    cv_.build(ctx.frame);
    counts_.assign(bins_, 0);
    means_.assign(bins_, 0);
    radius_ = bias_ = 0;
    owner_ = &ctx.runtime;
}

void ABF::destroy(const DestroyContext& /*ctx*/) { owner_ = nullptr; }

void ABF::launch(const LaunchContext& ctx)
{
    auto& frame = ctx.frame;
    const auto pair = internal::BuiltinCV::evaluate<DistanceCV>(cv_, frame, true, frame.block(kAtom_x.block));
    const double r = pair.geometry.value;
    if (!std::isfinite(r))
        throw std::runtime_error("ABF: nonfinite separation");
    if (r < lower_ || r >= upper_)
    {
        radius_ = r;
        bias_ = 0;
        return;
    }

    // Correct quotient rounding at a representable internal edge. Intervals are left-closed.
    int bin = std::min(static_cast<int>((r - lower_) / width_), bins_ - 1);
    if (bin > 0 && r < lower_ + bin * width_)
        --bin;
    else if (bin + 1 < bins_ && r >= lower_ + (bin + 1) * width_)
        ++bin;
    auto n = counts_[bin];
    auto mean = means_[bin];
    const int i = pair.rows[0];
    const int j = pair.rows[1];
    const auto& e = pair.geometry.gradient[0];
    const auto& exec = ctx.runtime.exec;
    const bool sample = ctx.forces_requested && !exec.initializing_forces && !exec.trial_evaluation;
    if (sample)
    {
        if (n == std::numeric_limits<BigInt>::max())
            throw std::overflow_error("ABF: sample count overflow");
        // At fixed midpoint the two atoms move by +/- e dr/2. The radial shell
        // measure contributes kBT d(log r²)/dr at the sampled distance.
        const auto fx = frame.span(kAtom_fx);
        const auto fy = frame.span(kAtom_fy);
        const auto fz = frame.span(kAtom_fz);
        const double projected = 0.5 * ((fx[i] - fx[j]) * e[0] + (fy[i] - fy[j]) * e[1] + (fz[i] - fz[j]) * e[2]);
        ++n;
        mean += (projected + twice_kt_ / r - mean) / static_cast<double>(n);
        if (!std::isfinite(mean))
            throw std::runtime_error("ABF: nonfinite force sample");
    }
    const double weight = std::clamp(2.0 * static_cast<double>(n) / static_cast<double>(full_samples_) - 1, 0.0, 1.0);
    const double b = -weight * mean;
    if (b != 0 && ctx.stress_requested)
    {
        md::Voigt6 virial;
        pair.geometry.virial(pair.count, b, virial.v);
        for (double value : virial.v)
            if (!std::isfinite(value))
                throw std::runtime_error("ABF: nonfinite virial");
        virial.flush_to(frame.meta.get(kStress));
    }
    if (b != 0 && ctx.forces_requested)
    {
        int axis = 0;
        for (const auto& key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            auto force = frame.span(key);
            const auto delta = b * e[axis++];
            force[i] += delta;
            force[j] -= delta;
        }
    }
    if (sample)
    {
        counts_[bin] = n;
        means_[bin] = mean;
    }
    radius_ = r;
    bias_ = b;
}
} // namespace ATV::cpu::bias
