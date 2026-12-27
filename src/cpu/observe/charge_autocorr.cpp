/// @file cpu/observe/charge_autocorr.cpp
#include "atomiverse/cpu/observe/charge_autocorr.h"
#include "atomiverse/cpu/dynamics/const_pot_bo.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>

namespace ATV {
namespace cpu {

ChargeChargeAutocorr::ChargeChargeAutocorr(md::ConstPotBO* conp, int every,
                                           int max_lag)
    : conp_(conp), every_(every) {
    if (!conp_)
        throw std::invalid_argument("ChargeChargeAutocorr: null ConstPotBO");
    if (every_ < 1)
        throw std::invalid_argument("ChargeChargeAutocorr: every must be ≥ 1");
    if (max_lag < 1)
        throw std::invalid_argument(
            "ChargeChargeAutocorr: max_lag must be ≥ 1");
    if (max_lag == std::numeric_limits<int>::max())
        throw std::invalid_argument(
            "ChargeChargeAutocorr: sample count exceeds int");
    history_.resize(max_lag + 1);
}

void ChargeChargeAutocorr::launch(const LaunchContext& ctx) {
    if (ctx.step % every_ != 0)
        return;
    const auto capacity = history_.size();
    history_[(start_ + count_) % capacity] = conp_->total_charge(0);
    if (static_cast<std::size_t>(count_) == capacity)
        start_ = (start_ + 1) % capacity;
    else
        ++count_;
    mean_valid_ = false;
}

double ChargeChargeAutocorr::C_lag(int lag) const {
    if (lag < 0 || lag >= count_)
        return 0;
    const auto values = std::span(history_).first(count_);
    if (!mean_valid_) {
        mean_ = std::accumulate(values.begin(), values.end(), 0.0) / count_;
        mean_valid_ = true;
    }
    // Advance both contiguous ranges to the next wrap boundary.
    auto i = start_;
    auto j = (start_ + lag) % values.size();
    double sum = 0;
    for (std::size_t left = count_ - lag; left;) {
        const auto length = std::min(left, values.size() - std::max(i, j));
        for (std::size_t k = 0; k < length; ++k)
            sum += (values[i + k] - mean_) * (values[j + k] - mean_);
        left -= length;
        i = (i + length) % values.size();
        j = (j + length) % values.size();
    }
    return sum / (count_ - lag);
}

} // namespace cpu
} // namespace ATV
