/// @file cpu/observe/electrode_charge.cpp
/// @brief ElectrodeChargeObserver implementation.

#include "atomiverse/cpu/observe/electrode_charge.h"

#include <algorithm>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/owned_range.h"

#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

namespace ATV {
namespace cpu {

ElectrodeChargeObserver::ElectrodeChargeObserver(std::vector<int> types,
                                                 BigInt capture_every)
    : electrode_types_(std::move(types)), totals_(electrode_types_.size()),
      every_(capture_every) {
    if (electrode_types_.empty())
        throw std::invalid_argument(
            "ElectrodeChargeObserver: need at least one electrode type");
    if (every_ < 0)
        throw std::invalid_argument("capture_every must be nonnegative");
    lookup_.reserve(electrode_types_.size());
    for (std::size_t i = 0; i < electrode_types_.size(); ++i)
        lookup_.emplace_back(electrode_types_[i], i);
    std::sort(lookup_.begin(), lookup_.end());
    if (std::adjacent_find(lookup_.begin(), lookup_.end(),
                           [](auto a, auto b) { return a.first == b.first; })
        != lookup_.end())
        throw std::invalid_argument(
            "ElectrodeChargeObserver requires distinct types");
}

void ElectrodeChargeObserver::prepare(BigInt steps, bool continued) {
    if (!every_)
        return;
    if (steps < 0)
        throw std::invalid_argument("negative MD step budget");
    const auto retained = continued ? steps_.size() : 0;
    const auto limit =
        std::min(steps_.max_size(), charges_.max_size() / totals_.size());
    const auto extra = steps / every_ + (steps % every_ != 0);
    if (std::cmp_greater(extra, limit - retained))
        throw std::length_error("electrode history exceeds storage limit");
    const auto rows = retained + extra;
    if (rows > steps_.capacity()
        || rows > charges_.capacity() / totals_.size()) {
        const auto capacity =
            std::max(rows, retained + std::min(retained, limit - retained));
        steps_.reserve(capacity);
        charges_.reserve(capacity * totals_.size());
    }
    if (!continued) {
        steps_.clear();
        charges_.clear();
    }
    row_limit_ = rows;
}

void ElectrodeChargeObserver::launch(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    const int n = owned_count(ctx); // ghosts would double-count owners' charge
    const StorageReal* __restrict q = f.span(kAtom_charge);
    const int* __restrict type = f.span(kAtom_type);

    const std::size_t ne = electrode_types_.size();
    totals_.assign(ne, 0.0);

    // A short linear scan is cheaper for the usual two plates.
    if (ne >= 64) {
        for (int i = 0; i < n; ++i) {
            const auto it = std::lower_bound(
                lookup_.begin(), lookup_.end(), type[i],
                [](const auto& entry, int id) { return entry.first < id; });
            if (it != lookup_.end() && it->first == type[i])
                totals_[it->second] += static_cast<double>(q[i]);
        }
    } else {
        for (int i = 0; i < n; ++i) {
            const int ti = type[i];
            for (std::size_t e = 0; e < ne; ++e) {
                if (ti == electrode_types_[e]) {
                    totals_[e] += static_cast<double>(q[i]);
                    break; // one type per electrode; types are exclusive
                }
            }
        }
    }

#ifdef ATV_HAS_MPI
    if (ctx.runtime.md.dd && ctx.runtime.mpi_size > 1
        && ctx.runtime.md.dd->cart_comm != MPI_COMM_NULL) {
        MPI_Allreduce(MPI_IN_PLACE, totals_.data(), static_cast<int>(ne),
                      MPI_DOUBLE, MPI_SUM, ctx.runtime.md.dd->cart_comm);
    }
#endif

    if (every_ && ctx.step % every_ == 0) {
        if (steps_.size() >= row_limit_)
            throw std::length_error(
                "call ElectrodeChargeObserver::prepare before MD.run");
        steps_.push_back(ctx.step);
        charges_.insert(charges_.end(), totals_.begin(), totals_.end());
    }

    // Frame meta: first ≤3 electrodes for thermo / write-back.
    MetaF64x3 pack{{0.0, 0.0, 0.0}};
    for (std::size_t e = 0; e < ne && e < 3; ++e)
        pack[e] = totals_[e];
    if (!f.meta.contains(kElectrodeCharge.key))
        f.meta.insert(kElectrodeCharge, pack);
    else
        f.meta.get(kElectrodeCharge) = pack;
}

} // namespace cpu
} // namespace ATV
