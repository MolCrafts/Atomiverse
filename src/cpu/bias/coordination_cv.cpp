#include "atomiverse/cpu/bias/coordination_cv.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"

namespace ATV::cpu::bias
{

CoordinationCV::CoordinationCV(double switch_distance, double cutoff)
    : onset_(switch_distance), cutoff_(cutoff), inverse_width_(0)
{
    if (cutoff_ > onset_)
        inverse_width_ = 1 / (cutoff_ - onset_);
    if (!(onset_ >= 0 && onset_ < cutoff_) || !std::isfinite(cutoff_ * cutoff_) || cutoff_ * cutoff_ == 0 ||
        !std::isfinite(inverse_width_))
    {
        throw std::invalid_argument(
            "CoordinationCV: use finite 0 <= switch_distance < cutoff with representable width and squared cutoff");
    }
}

void CoordinationCV::prepare(const Frame& frame, std::vector<double>& gradient)
{
    // Each chunk owns a dense gradient. Limit their number by the work
    // available to amortize clearing and combining those arrays.
    const int n = frame.nlocal();
    const int chunks = std::min(device::max_team(), std::max(1, n / 1024));
    partials_.resize(chunks);
    gradient.resize(3ULL * frame.capacity() * chunks);
}

double CoordinationCV::evaluate(const LaunchContext& ctx, double* gradient, md::Voigt6* strain)
{
    const auto& frame = ctx.frame;
    const int n = frame.nlocal();
    constexpr auto selection = "CoordinationCV: supply atoms.group_mask as one nonnegative integer per atom with "
                               "kColMigrate and both groups present (1 for A, 2 for B, 3 for both)";
    const auto& columns = frame.block(kAtomGroupMask.block).columns();
    const auto column = columns.find(kAtomGroupMask.key);
    if (column == columns.end() || column->second.dtype() != kAtomGroupMask.dtype || column->second.cols() != 1 ||
        !(column->second.flags() & kColMigrate) || column->second.unset())
        throw std::invalid_argument(selection);
    const auto* mask = frame.span(kAtomGroupMask).data();
    int groups = 0;
    for (int i = 0; i < n; ++i)
        groups |= mask[i];
    if (groups < 0 || (groups & 3) != 3)
        throw std::invalid_argument(selection);

    const NearestPairs pairs(ctx, NeighborListMode::Half, cutoff_, "CoordinationCV");
    const int chunks = static_cast<int>(partials_.size());
    const auto stride = 3 * static_cast<std::ptrdiff_t>(n);
    const double inner = onset_ * onset_;
    const double outer = cutoff_ * cutoff_;
#pragma omp parallel for schedule(static) if (chunks > 1)
    for (int c = 0; c < chunks; ++c)
    {
        Partial sum;
        auto* g = gradient ? gradient + c * stride : nullptr;
        if (g)
            std::fill_n(g, stride, 0.);
        const auto begin = static_cast<int>(static_cast<std::int64_t>(n) * c / chunks);
        const auto end = static_cast<int>(static_cast<std::int64_t>(n) * (c + 1) / chunks);
        for (int i = begin; i < end; ++i)
        {
            // Swap the two membership bits to get the allowed partner bits.
            const int partners = ((mask[i] & 1) << 1) | ((mask[i] & 2) >> 1);
            if (!partners)
                continue;
            const auto accumulate = [&](int j, double dx, double dy, double dz, double r2) {
                if (r2 >= outer)
                    return;
                if (r2 <= inner)
                {
                    sum.value += 1;
                    return;
                }
                // Evaluate the shorter tail to avoid cancellation near cutoff.
                const double r = std::sqrt(r2);
                const double left = r - onset_;
                const double right = cutoff_ - r;
                const double u = std::min(left, right) * inverse_width_;
                const double tail = u * u * u * (10 + u * (6 * u - 15));
                sum.value += left < right ? 1 - tail : tail;
                if (!g && !strain)
                    return;
                const double q = u * (1 - u);
                const double ds = -30 * q * q * inverse_width_ / r;
                const double gx = ds * dx;
                const double gy = ds * dy;
                const double gz = ds * dz;
                if (g)
                {
                    auto* a = g + 3LL * i;
                    auto* b = g + 3LL * j;
                    a[0] += gx;
                    a[1] += gy;
                    a[2] += gz;
                    b[0] -= gx;
                    b[1] -= gy;
                    b[2] -= gz;
                }
                if (strain)
                    sum.strain.add_pair(dx, dy, dz, gx, gy, gz);
            };
            pairs.for_each(i, accumulate, [&](int j) { return i != j && (partners & mask[j]); });
        }
        partials_[c] = sum;
    }
    double value = 0;
    for (int c = 0; c < chunks; ++c)
    {
        value += partials_[c].value;
        if (strain)
            *strain += partials_[c].strain;
        if (gradient && c)
        {
            for (std::ptrdiff_t i = 0; i < stride; ++i)
                gradient[i] += gradient[c * stride + i];
        }
    }
    return value;
}

} // namespace ATV::cpu::bias
