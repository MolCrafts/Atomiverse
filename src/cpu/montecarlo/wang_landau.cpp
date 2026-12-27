#include "atomiverse/cpu/montecarlo/wang_landau.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

#include "atomiverse/cpu/montecarlo/mc.h"

namespace ATV::cpu::mc {

const WangLandau& MC::wang_landau() const {
    auto* policy = dynamic_cast<const WangLandau*>(outcome_.get());
    if (!policy)
        throw std::logic_error("MC has no WangLandau policy installed");
    return *policy;
}

WangLandau::WangLandau(double lower, double upper, int bins, double initial,
                       double terminal, double flatness, BigInt interval,
                       double min_log_growth)
    : lower_(lower), upper_(upper), initial_(initial), terminal_(terminal),
      flatness_(flatness), gamma_(initial), min_log_growth_(min_log_growth),
      interval_(interval) {
    if (bins <= 0 || !(lower < upper) || !std::isfinite(upper - lower))
        throw std::invalid_argument(
            "WangLandau requires increasing finite bounds and positive bins");
    width_ = (upper - lower) / bins;
    if (!(width_ > 0) || lower + width_ == lower || upper - width_ == upper)
        throw std::invalid_argument(
            "WangLandau bin width is not representable");
    inverse_width_ = 1 / width_;
    if (!(0 < terminal && terminal < initial && std::isfinite(initial))
        || !(0 < flatness && flatness <= 1) || interval <= 0)
        throw std::invalid_argument(
            "WangLandau requires 0 < terminal < initial, 0 < flatness <= 1 and "
            "a positive interval");
    if (!std::isfinite(min_log_growth) || min_log_growth < 0)
        throw std::invalid_argument(
            "WangLandau min_log_growth must be finite and nonnegative");
    log_dos_.resize(bins);
    histogram_.resize(bins);
}

int WangLandau::bin_(double energy) const {
    if (!(energy >= lower_ && energy < upper_))
        return -1;
    const double offset = energy - lower_;
    const double scaled = std::isfinite(inverse_width_)
                              ? offset * inverse_width_
                              : offset / width_;
    const int last = static_cast<int>(log_dos_.size()) - 1;
    int i = static_cast<int>(std::min(scaled, static_cast<double>(last)));
    // Interpolate from the endpoints so a rounded width cannot shift an edge.
    const auto edge = [&](int k) {
        const int bins = last + 1;
        // Equal weights cancel before multiplication. Scaling both endpoints
        // first can lose the midpoint even in extended precision.
        if (k == bins - k)
            return std::midpoint(static_cast<long double>(lower_),
                                 static_cast<long double>(upper_));
        return ((bins - k) * static_cast<long double>(lower_)
                + k * static_cast<long double>(upper_))
               / bins;
    };
    if (i > 0 && energy < edge(i))
        --i;
    else if (i < last && energy >= edge(i + 1))
        ++i;
    return i;
}

void WangLandau::on_start(const LoopState& s) {
    const int bin = bin_(s.frame.meta.get(kEnergy));
    if (bin < 0)
        throw std::invalid_argument(
            "WangLandau initial energy outside [lower, upper)");
    current_ = bin;
    gamma_ = initial_;
    refinements_ = 0;
    visits_ = 0;
    std::ranges::fill(log_dos_, 0.);
    std::ranges::fill(histogram_, 0);
}

Outcome WangLandau::after_stages(const LoopState& s) {
    const auto& mc = s.runtime.mc;
    if (!mc.proposal || !mc.rng || current_ < 0)
        throw std::logic_error("WangLandau requires an initialized MC run");
    const auto& txn = *mc.proposal;
    if (txn.verb != Transaction::Verb::None
        && txn.verb != Transaction::Verb::Displace)
        throw std::invalid_argument(
            "WangLandau supports only displacement trials");
    const double energy = s.frame.meta.get(kEnergy);
    if (std::isnan(energy))
        throw std::invalid_argument("WangLandau trial energy is NaN");
    Outcome result = Outcome::Rollback;
    if (txn.verb == Transaction::Verb::Displace) {
        const double correction = txn.require_log_proposal_ratio();
        const int trial = bin_(energy);
        if (trial >= 0 && std::isfinite(correction)) {
            const double ratio =
                log_dos_[current_] - log_dos_[trial] + correction;
            if (ratio >= 0
                || std::log(std::uniform_real_distribution<double>{}(*mc.rng))
                       < ratio) {
                current_ = trial;
                result = Outcome::Commit;
            }
        }
    }

    if (!complete()) {
        log_dos_[current_] += gamma_;
        ++histogram_[current_];
        if (++visits_ % interval_ == 0
            && gamma_ * visits_ >= min_log_growth_ * histogram_.size()) {
            const auto minimum = *std::ranges::min_element(histogram_);
            if (minimum > 0
                && minimum >= flatness_ * visits_ / histogram_.size()) {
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
