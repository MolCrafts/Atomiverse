/// @file cpu/observe/constant_count_gate.h
/// @brief Shared part of the trajectory observers: the constant-atom-count check, the outcome that
/// their results are read through, and the packers of the blocked-x|y|z / cell-matrix snapshot.
///
/// The asynchronous trajectory observers (RDF/MSD/VACF) require a constant atom count over the
/// captured window (single rank, no migration). A snapshot that they cannot use stops the run.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/log.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/types.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"

namespace ATV::cpu
{

/// @brief Holds every snapshot to the atom count of the first.
class ConstantCountGate
{
  public:
    /// @param n atom count of the incoming snapshot.
    /// @throws std::runtime_error when it is not that of the first snapshot.
    void require(int n)
    {
        if (n_atoms_ == 0)
            n_atoms_ = n;
        if (n != n_atoms_)
        {
            throw std::runtime_error("the snapshot has " + std::to_string(n) + " atoms, the first had " +
                                     std::to_string(n_atoms_));
        }
    }

  private:
    int n_atoms_ = 0;
};

/// @brief Whether an observer has its result, or why not.
///
/// The result is computed while the driver is destroyed, where nothing may be thrown. A failure is
/// logged there and thrown to whoever reads the result.
class Outcome
{
  public:
    /// @brief Compute the result and keep a failure.
    template <class Compute>
    void evaluate(const char* observer, Compute&& compute)
    {
        try
        {
            compute();
            failure_ = nullptr;
        }
        catch (const std::exception& e)
        {
            ATV_ERROR("{}: no result: {}", observer, e.what());
            failure_ = std::current_exception();
        }
    }

    /// @throws the failure of `evaluate`, or std::logic_error while the run has not ended.
    void require() const
    {
        if (failure_)
            std::rethrow_exception(failure_);
    }

  private:
    std::exception_ptr failure_ =
        std::make_exception_ptr(std::logic_error("no result yet: it exists once the driver of the run is destroyed"));
};

/// @brief Keep correlator rows tied to stable atom tags and equally spaced captures.
/// Atom replacement or a missing capture invalidates a time correlation rather
/// than silently joining unrelated atoms or compressing its time axis.
class CorrelationInput
{
  public:
    /// @brief A gap must also invalidate the curve when the driver finalizes a partial series.
    void require_uniform_spacing() const
    {
        if (!uniform_)
            throw std::runtime_error("correlator snapshots are not equally spaced");
    }

    void pack(std::vector<double>& out, std::span<const std::int64_t> tags, std::span<const double> a,
              std::span<const double> b, std::span<const double> c, int n, BigInt step, int stride)
    {
        const auto count = static_cast<std::size_t>(n);
        if (tags.size() < count || a.size() < count || b.size() < count || c.size() < count)
            throw std::runtime_error("correlator snapshot lacks tags or captured fields");
        if (ready_ && static_cast<std::int64_t>(step) - last_step_ != stride)
            uniform_ = false;
        require_uniform_spacing();
        order_.resize(count);
        std::iota(order_.begin(), order_.end(), 0);
        std::ranges::sort(order_, [&](int i, int j) { return tags[i] < tags[j]; });
        for (std::size_t i = 0; i < count; ++i)
        {
            const auto tag = tags[order_[i]];
            if (tag <= 0 || (i && tag == tags[order_[i - 1]]))
                throw std::runtime_error("correlator requires unique positive atom tags");
            if (ready_ && (count != tags_.size() || tag != tags_[i]))
                throw std::runtime_error("correlator atom identities changed");
        }
        if (!ready_)
        {
            tags_.resize(count);
            for (std::size_t i = 0; i < count; ++i)
                tags_[i] = tags[order_[i]];
        }
        out.resize(3 * count);
        for (std::size_t i = 0; i < count; ++i)
        {
            const int row = order_[i];
            out[i] = a[row];
            out[count + i] = b[row];
            out[2 * count + i] = c[row];
        }
        last_step_ = step;
        ready_ = true;
    }

    /// @brief Add the cell translations to the positions just packed in tag order.
    /// @param positions Blocked x|y|z [run length].
    /// @param box Cell at this capture.
    /// @param images Three signed image counters per original atom row.
    void unwrap(std::span<double> positions, const Box& box, std::span<const ImageInt> images) const
    {
        const auto n = order_.size();
        if (images.size() != 3 * n || positions.size() != 3 * n)
            throw std::invalid_argument("MSD requires three positions and image flags per atom");
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto shift = internal::image_offset(box, images.data(), order_[i]);
            positions[i] += shift[0];
            positions[n + i] += shift[1];
            positions[2 * n + i] += shift[2];
        }
    }

  private:
    std::vector<int> order_;
    std::vector<std::int64_t> tags_;
    std::int64_t last_step_ = 0;
    bool ready_ = false;
    bool uniform_ = true;
};

/// @brief A snapshot's cell matrix H as molpy takes it: row-major, widened to
/// double.
/// @param box the snapshot's cell [Å].
/// @return the nine values of `box.cell()` [Å], row-major.
inline std::array<double, 9> cell_matrix(const Box& box)
{
    std::array<double, 9> h{};
    const auto& c = box.cell();
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
            h[i * 3 + j] = static_cast<double>(c(i, j));
    }
    return h;
}

/// @brief Pack one snapshot's three per-atom fields into a reusable blocked
/// `a|b|c` scratch buffer (`scratch[0..n) = a`, `[n..2n) = b`, `[2n..3n) = c`).
///
/// @param scratch reused across frames — resized once, no steady-state
/// allocation. @param a,b,c per-atom source fields (e.g. x/y/z or vx/vy/vz).
/// @param n number of owned atoms to copy from each field.
inline void pack_blocked(std::vector<double>& scratch, std::span<const double> a, std::span<const double> b,
                         std::span<const double> c, int n)
{
    const auto un = static_cast<std::size_t>(n);
    scratch.resize(3 * un);
    for (std::size_t i = 0; i < un; ++i)
    {
        scratch[i] = a[i];
        scratch[un + i] = b[i];
        scratch[2 * un + i] = c[i];
    }
}

} // namespace ATV::cpu
