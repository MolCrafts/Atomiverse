/// @file cpu/replica/replica_expansion.cpp
/// @brief Band and identity expansions.

#include "atomiverse/cpu/replica/replica_expansion.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cpu/replica/internal/band_rows.h"
#include "atomiverse/cpu/replica/internal/prescribed_band.h"
#include "atomiverse/cpu/replica/replica_set.h"

namespace ATV::cpu
{

namespace internal
{
using ATV::minimizer::kAtomFixed;

void BandRows::validate(const Frame& start, const Frame& other, bool wrap) const
{
    if (start.blocks.contains("fixed_axes") || other.blocks.contains("fixed_axes"))
        throw std::invalid_argument("Bands require whole atoms.fixed rows, not fixed_axes");
    if (other.nlocal() != start.nlocal())
        throw std::invalid_argument("Band images need the same atom count");
    const auto mobile = minimizer::internal::mobile_count(other, false);
    if (start.has("atoms", "fixed") != mobile.has_value() || mobile.value_or(other.nlocal()) != count_)
        throw std::invalid_argument("Supply matching atoms.fixed on every band image");
    if (!mobile || count_ == start.nlocal())
        return;
    const auto fixed = start.span(kAtomFixed);
    const auto flags = other.span(kAtomFixed);
    const auto x = start.span(kAtom_x);
    const auto y = start.span(kAtom_y);
    const auto z = start.span(kAtom_z);
    const auto ox = other.span(kAtom_x);
    const auto oy = other.span(kAtom_y);
    const auto oz = other.span(kAtom_z);
    for (int i = 0; i < start.nlocal(); ++i)
    {
        if (fixed[i] != flags[i])
            throw std::invalid_argument("Supply matching atoms.fixed on every band image");
        if (!fixed[i])
            continue;
        const auto same = [](StorageReal a, StorageReal b) {
            using Bits = std::array<std::byte, sizeof(StorageReal)>;
            return std::isfinite(a) && std::bit_cast<Bits>(a) == std::bit_cast<Bits>(b);
        };
        if (!same(x[i], ox[i]) || !same(y[i], oy[i]) || !same(z[i], oz[i]))
            throw std::invalid_argument("Supply finite, bit-identical positions for atoms.fixed");
        if (wrap)
        {
            double a = x[i];
            double b = y[i];
            double c = z[i];
            start.box.wrap_into(a, b, c, nullptr);
            if (!same(x[i], a) || !same(y[i], b) || !same(z[i], c))
                throw std::invalid_argument("Supply atoms.fixed invariant under box wrapping");
        }
    }
}

void BandRows::build(const Frame& start, const Frame& end, bool wrap)
{
    count_ = minimizer::internal::mobile_count(start, false).value_or(start.nlocal());
    if (!count_)
        throw std::invalid_argument("Band needs at least one mobile atom. Check atoms.fixed");
    validate(start, end, wrap);
    mobile_.clear();
    if (count_ < start.nlocal())
    {
        mobile_.reserve(count_);
        const auto fixed = start.span(kAtomFixed);
        for (int i = 0; i < start.nlocal(); ++i)
        {
            if (!fixed[i])
                mobile_.push_back(i);
        }
    }
}

void BandRows::build(const ReplicaSet& band)
{
    if (band.size() < 2)
        throw std::invalid_argument("Supply at least two band images");
    build(band.frame(0), band.frame(1));
    for (int i = 2; i < band.size(); ++i)
        validate(band.frame(0), band.frame(i), false);
}

void BandRows::clear_reactions(Frame& image) const
{
    const int n = image.nlocal();
    if (count_ == n)
        return;
    const auto fixed = image.span(kAtomFixed);
    auto fx = image.span(kAtom_fx);
    auto fy = image.span(kAtom_fy);
    auto fz = image.span(kAtom_fz);
    for (int i = 0; i < n; ++i)
    {
        if (fixed[i])
            fx[i] = fy[i] = fz[i] = 0;
    }
}

void BandRows::interpolate(Frame& out, const Frame& start, const Frame& end, double t) const
{
    if (t == 0)
        return;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        auto dst = out.span(key);
        const auto left = start.span(key);
        const auto right = end.span(key);
        for (int j = 0; j < count_; ++j)
        {
            const int i = (*this)[j];
            dst[i] = t == 1 ? right[i] : std::fma(1 - t, left[i], t * right[i]);
        }
    }
}
} // namespace internal

LinearInterpolation::LinearInterpolation(cpu::Frame final_state, int n_images)
    : final_(std::move(final_state)), n_images_(n_images)
{
    if (n_images < 3)
    {
        throw std::invalid_argument("LinearInterpolation: n_images must be >= 3 (got " + std::to_string(n_images) +
                                    ") — with two images there is nothing between the endpoints to "
                                    "relax, "
                                    "which is not a path calculation");
    }
}

std::vector<Replica> LinearInterpolation::expand(const cpu::Frame& initial) const
{
    internal::BandRows rows;
    rows.build(initial, final_);
    std::vector<Replica> replicas;
    replicas.reserve(n_images_);
    for (int im = 0; im < n_images_; ++im)
    {
        // t = 0 at the initial state, 1 at the final state. This is also the replica's
        // parameter: for a band, the thing that distinguishes an image from its siblings
        // IS its position along the path.
        const double t = static_cast<double>(im) / static_cast<double>(n_images_ - 1);

        Replica r{initial, t}; // copies topology, masses, types, box — all shared
        rows.interpolate(r.frame, initial, final_, t);
        replicas.push_back(std::move(r));
    }
    return replicas;
}

namespace
{
void collapse_highest(const std::vector<Replica>& replicas, Frame& out)
{
    if (replicas.empty())
        throw std::logic_error("Cannot collapse an empty band");

    int best = 0;
    for (int i = 1; i < static_cast<int>(replicas.size()); ++i)
    {
        if (replicas[i].frame.meta.get(kEnergy) > replicas[best].frame.meta.get(kEnergy))
            best = i;
    }
    const cpu::Frame& saddle = replicas[best].frame;
    const int n = out.nlocal();
    // Two DISTINCT frames (saddle / out) — separate pointer names, never shared.
    const StorageReal* __restrict sad_x = saddle.span(kAtom_x);
    const StorageReal* __restrict sad_y = saddle.span(kAtom_y);
    const StorageReal* __restrict sad_z = saddle.span(kAtom_z);
    StorageReal* __restrict out_x = out.span(kAtom_x);
    StorageReal* __restrict out_y = out.span(kAtom_y);
    StorageReal* __restrict out_z = out.span(kAtom_z);
    for (int i = 0; i < n; ++i)
    {
        out_x[i] = sad_x[i];
        out_y[i] = sad_y[i];
        out_z[i] = sad_z[i];
    }
    out.meta.copy_serializable_from(saddle.meta);
}

} // namespace

void LinearInterpolation::collapse(const std::vector<Replica>& replicas, Frame& out) const
{
    collapse_highest(replicas, out);
}

internal::PrescribedBand::PrescribedBand(const Frame& initial, std::span<const Frame> tail) : tail_(tail)
{
    if (tail.size() < 2 || tail.size() >= std::numeric_limits<int>::max())
        throw std::invalid_argument("PrescribedBand requires interior images followed by the final image");
    const int n = initial.nlocal();
    if (n <= 0 || n_replicas() > std::numeric_limits<int>::max() / 3 / n)
        throw std::invalid_argument("PrescribedBand requires a nonempty system within band capacity");
    for (std::size_t i = 0; i < tail_.size(); ++i)
    {
        const auto& previous = i == 0 ? initial : tail_[i - 1];
        const auto& current = tail_[i];
        if (current.nlocal() != n)
        {
            throw std::invalid_argument("PrescribedBand image " + std::to_string(i + 1) +
                                        " has a different atom count");
        }
        bool same = true;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            const auto* x = current.span(key).data();
            if (!std::equal(x, x + n, previous.span(key).data()))
            {
                same = false;
                break;
            }
        }
        if (same)
        {
            throw std::invalid_argument("PrescribedBand images " + std::to_string(i) + " and " + std::to_string(i + 1) +
                                        " coincide");
        }
    }
}

std::vector<Replica> internal::PrescribedBand::expand(const Frame& initial) const
{
    std::vector<Replica> replicas;
    replicas.reserve(n_replicas());
    replicas.push_back({initial, 0.0});
    BandRows rows;
    for (const auto& image : tail_)
    {
        // Check each supplied mask before the initial Frame supplies the shared columns.
        rows.build(initial, image);
        const double t = static_cast<double>(replicas.size()) / static_cast<double>(tail_.size());
        auto& replica = replicas.emplace_back(initial, t);
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            std::copy_n(image.span(key).data(), initial.nlocal(), replica.frame.span(key).data());
    }
    return replicas;
}

void internal::PrescribedBand::collapse(const std::vector<Replica>& replicas, Frame& out) const
{
    collapse_highest(replicas, out);
}

IdentityReplication::IdentityReplication(std::vector<double> parameters) : parameters_(std::move(parameters))
{
    if (parameters_.size() < 2)
    {
        throw std::invalid_argument("IdentityReplication: needs >= 2 replicas (got " +
                                    std::to_string(parameters_.size()) +
                                    ") — one replica is not a replica set, it is a Frame");
    }
}

std::vector<Replica> IdentityReplication::expand(const cpu::Frame& initial) const
{
    std::vector<Replica> replicas;
    replicas.reserve(parameters_.size());
    for (const double p : parameters_)
        replicas.push_back(Replica{initial, p});
    return replicas;
}

void IdentityReplication::collapse(const std::vector<Replica>& replicas, cpu::Frame& out) const
{
    if (replicas.empty())
        throw std::logic_error("IdentityReplication::collapse: no replicas");
    const cpu::Frame& r0 = replicas[0].frame;
    const int n = out.nlocal();
    // Two DISTINCT frames (r0 / out) — separate pointer names, never shared.
    const StorageReal* __restrict r0_x = r0.span(kAtom_x);
    const StorageReal* __restrict r0_y = r0.span(kAtom_y);
    const StorageReal* __restrict r0_z = r0.span(kAtom_z);
    StorageReal* __restrict out_x = out.span(kAtom_x);
    StorageReal* __restrict out_y = out.span(kAtom_y);
    StorageReal* __restrict out_z = out.span(kAtom_z);
    for (int i = 0; i < n; ++i)
    {
        out_x[i] = r0_x[i];
        out_y[i] = r0_y[i];
        out_z[i] = r0_z[i];
    }
    out.meta.copy_serializable_from(r0.meta);
}

} // namespace ATV::cpu
