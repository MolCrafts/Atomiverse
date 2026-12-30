/// @file cpu/bias/abf.cpp
#include "atomiverse/cpu/bias/abf.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "compact.h"

namespace ATV::cpu::bias
{
ABF::ABF(DistanceCV cv, double lower, double upper, int bins, double temperature, BigInt full_samples)
    : cv_(std::move(cv)), lower_(lower), upper_(upper), width_(0), bins_(bins), temperature_(temperature),
      full_samples_(full_samples)
{
    if (!std::isfinite(lower) || !std::isfinite(upper) || lower < 0 || upper <= lower || bins < 1 ||
        !std::isfinite(temperature) || temperature <= 0 || full_samples < 1)
    {
        throw std::invalid_argument(
            "ABF: require finite 0 <= lower < upper and positive bins, temperature and full_samples");
    }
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
    int bin = static_cast<int>(std::min((r - lower_) / width_, static_cast<double>(bins_ - 1)));
    if (bin > 0 && r < lower_ + bin * width_)
    {
        --bin;
    }
    else if (bin + 1 < bins_ && r >= lower_ + (bin + 1) * width_)
    {
        ++bin;
    }
    auto n = counts_[bin];
    auto mean = means_[bin];
    const int i = pair.rows[0];
    const int j = pair.rows[1];
    const auto& e = pair.geometry.gradient[0];
    const auto& exec = ctx.runtime.exec;
    const bool sample = ctx.forces_requested && !exec.initializing_forces && !exec.trial_evaluation;
    Span<AccReal> force[3];
    if (ctx.forces_requested)
    {
        force[0] = frame.span(kAtom_fx);
        force[1] = frame.span(kAtom_fy);
        force[2] = frame.span(kAtom_fz);
    }
    if (sample)
    {
        if (n == std::numeric_limits<BigInt>::max())
            throw std::overflow_error("ABF: sample count overflow");
        // At fixed midpoint the two atoms move by +/- e dr/2. The radial shell
        // measure contributes kBT d(log r²)/dr at the sampled distance.
        double projected = 0;
        for (int d = 0; d < 3; ++d)
            projected += 0.5 * (force[d][i] - force[d][j]) * e[d];
        ++n;
        mean += (projected + twice_kt_ / r - mean) / static_cast<double>(n);
        if (!std::isfinite(mean))
            throw std::runtime_error("ABF: nonfinite force sample");
    }
    const double weight = std::clamp(2.0 * static_cast<double>(n) / static_cast<double>(full_samples_) - 1, 0.0, 1.0);
    const double b = -weight * mean;
    if (b != 0)
    {
        // Validate both outputs before publishing forces or advancing the bin.
        double first[3]{};
        double second[3]{};
        if (ctx.forces_requested)
        {
            for (int d = 0; d < 3; ++d)
            {
                const double delta = b * e[d];
                first[d] = force[d][i] + delta;
                second[d] = force[d][j] - delta;
                if (!std::isfinite(first[d]) || !std::isfinite(second[d]))
                    throw std::runtime_error("ABF: nonfinite corrected force");
            }
        }
        if (ctx.stress_requested)
        {
            md::Voigt6 virial;
            pair.geometry.virial(pair.count, b, virial.v);
            auto& stress = frame.meta.get(kStress);
            for (int k = 0; k < 6; ++k)
            {
                if (!std::isfinite(stress[k] + virial.v[k]))
                    throw std::runtime_error("ABF: nonfinite virial");
            }
            virial.flush_to(stress);
        }
        if (ctx.forces_requested)
        {
            for (int d = 0; d < 3; ++d)
            {
                force[d][i] = first[d];
                force[d][j] = second[d];
            }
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
