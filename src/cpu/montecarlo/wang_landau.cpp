#include "atomiverse/cpu/montecarlo/wang_landau.h"
#include "atomiverse/core/random.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

#include "atomiverse/cpu/montecarlo/mc.h"

namespace ATV::cpu::mc
{

const WangLandau& MC::wang_landau() const
{
    const auto* policy = dynamic_cast<const WangLandau*>(outcome_.get());
    if (!policy)
        throw std::logic_error("MC has no WangLandau policy installed");
    return *policy;
}

WangLandau::WangLandau(double lower, double upper, int bins, double initial, double terminal, double flatness,
                       BigInt interval, double min_log_growth)
    : lower_(lower), upper_(upper), initial_(initial), terminal_(terminal), flatness_(flatness), gamma_(initial),
      min_log_growth_(min_log_growth), interval_(interval)
{
    if (bins <= 0 || !(lower < upper) || !std::isfinite(upper - lower))
        throw std::invalid_argument("WangLandau requires increasing finite bounds and positive bins");
    width_ = (upper - lower) / bins;
    if (!(width_ > 0) || lower + width_ == lower || upper - width_ == upper)
        throw std::invalid_argument("WangLandau bin width is not representable");
    inverse_width_ = 1 / width_;
    if (!(0 < terminal && terminal < initial && std::isfinite(initial)) || !(0 < flatness && flatness <= 1) ||
        interval <= 0)
    {
        throw std::invalid_argument("WangLandau requires 0 < terminal < initial, 0 < flatness <= 1 and "
                                    "a positive interval");
    }
    if (!std::isfinite(min_log_growth) || min_log_growth < 0)
        throw std::invalid_argument("WangLandau min_log_growth must be finite and nonnegative");
    log_dos_.resize(bins);
    histogram_.resize(bins);
}

int WangLandau::bin_(double energy) const
{
    if (!(energy >= lower_ && energy < upper_))
        return -1;
    const double offset = energy - lower_;
    const double scaled = std::isfinite(inverse_width_) ? offset * inverse_width_ : offset / width_;
    const int last = static_cast<int>(log_dos_.size()) - 1;
    int i = static_cast<int>(std::min(scaled, static_cast<double>(last)));
    // Compare (bins-k)*lower + k*upper - bins*energy with zero. Only
    // resolve roundoff when cancellation could change the sign.
    const auto below_edge = [&](int k) {
        // One type for every product: libc++ evaluates an FMA of mixed types in double.
        const long double bins = last + 1;
        const long double lower = lower_;
        const long double upper = upper_;
        const long double value = energy;
        const long double a = (bins - k) * lower;
        const long double b = k * upper;
        const long double c = -bins * value;
        const long double delta = a + b + c;
        const auto scale = std::abs(a) + std::abs(b) + std::abs(c);
        if (std::abs(delta) > 4 * std::numeric_limits<long double>::epsilon() * scale)
            return delta > 0;

        // Sum the three products and their FMA residuals as a short
        // expansion. TwoSum retains each addition's rounding error, so
        // the leading nonzero term decides even at an exact edge.
        long double terms[6]{a,
                             b,
                             c,
                             std::fma(bins - k, lower, -a),
                             std::fma(static_cast<long double>(k), upper, -b),
                             std::fma(-bins, value, -c)};
        for (int n = 1; n < 6; ++n)
        {
            long double sum = terms[n];
            for (int j = 0; j < n; ++j)
            {
                const auto next = sum + terms[j];
                const auto v = next - sum;
                terms[j] = (sum - (next - v)) + (terms[j] - v);
                sum = next;
            }
            terms[n] = sum;
        }
        return terms[5] > 0;
    };
    if (i > 0 && below_edge(i))
    {
        --i;
    }
    else if (i < last && !below_edge(i + 1))
    {
        ++i;
    }
    return i;
}

void WangLandau::on_start(const LoopState& s)
{
    const int bin = bin_(s.frame.meta.get(kEnergy));
    if (bin < 0)
        throw std::invalid_argument("WangLandau initial energy outside [lower, upper)");
    current_ = bin;
    gamma_ = initial_;
    refinements_ = 0;
    visits_ = 0;
    std::ranges::fill(log_dos_, 0.);
    std::ranges::fill(histogram_, 0);
}

Outcome WangLandau::after_stages(const LoopState& s)
{
    const auto& mc = s.runtime.mc;
    if (!mc.proposal || !mc.rng || current_ < 0)
        throw std::logic_error("WangLandau requires an initialized MC run");
    const auto& txn = *mc.proposal;
    if (txn.verb() != Transaction::Verb::None && txn.verb() != Transaction::Verb::Displace)
        throw std::invalid_argument("WangLandau supports only displacement trials");
    const double energy = s.frame.meta.get(kEnergy);
    if (std::isnan(energy))
        throw std::invalid_argument("WangLandau trial energy is NaN");
    Outcome result = Outcome::Rollback;
    if (txn.verb() == Transaction::Verb::Displace)
    {
        const double correction = txn.require_log_proposal_ratio();
        const int trial = bin_(energy);
        if (trial >= 0 && std::isfinite(correction))
        {
            const double ratio = log_dos_[current_] - log_dos_[trial] + correction;
            if (ratio >= 0 || std::log(random::UniformReal{}(*mc.rng)) < ratio)
            {
                current_ = trial;
                result = Outcome::Commit;
            }
        }
    }

    if (!complete())
    {
        log_dos_[current_] += gamma_;
        ++histogram_[current_];
        ++visits_;
        if (visits_ % interval_ == 0 && gamma_ * visits_ >= min_log_growth_ * histogram_.size())
        {
            const auto minimum = *std::ranges::min_element(histogram_);
            if (minimum > 0 && minimum >= flatness_ * visits_ / histogram_.size())
            {
                gamma_ *= 0.5;
                ++refinements_;
                visits_ = 0;
                std::ranges::fill(histogram_, 0);
            }
        }
    }
    return result;
}

} // namespace ATV::cpu::mc
