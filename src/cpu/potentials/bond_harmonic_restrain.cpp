#include "atomiverse/cpu/potentials/bond_harmonic_restrain.h"
#include "atomiverse/cpu/device/team.h"
#include "internal/harmonic_stretch.h"
#include "internal/resolve_bonds.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
BondHarmonicRestrain::BondHarmonicRestrain(std::vector<double> K) : k_(std::move(K))
{
    if (k_.empty() || !std::ranges::all_of(k_, [](double k) { return std::isfinite(k); }))
        throw std::invalid_argument("BondHarmonicRestrain: supply a nonempty table of finite K values");
}

void BondHarmonicRestrain::build(const BuildContext& ctx)
{
    const auto& f = ctx.frame;
    const auto slots = f.meta.get(kBondPerAtom);
    if (slots < 0 || slots > f.span(kAtom_bond_atom).cols() || slots > f.span(kAtom_bond_type).cols())
        throw std::runtime_error("BondHarmonicRestrain: reserve the declared bond slots on the Frame");
    const auto capacity = static_cast<std::size_t>(f.capacity()) * slots;
    cache_.flat.reserve(3 * capacity);
    lengths_.reserve(capacity);
    rows_.resize(f.capacity());
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), f.capacity());
    resolve({ctx.runtime, ctx.frame});
}

void BondHarmonicRestrain::resolve(const LaunchContext& ctx)
{
    const auto& f = ctx.frame;
    const auto n = static_cast<std::size_t>(f.nlocal());
    if (units_ && (*units_ != ctx.runtime.units.name() || scales_ != ctx.runtime.units.reference()))
        throw std::runtime_error("BondHarmonicRestrain: keep the reference unit style across runs");
    if (n > rows_.size() || (units_ && n > reference_.size()))
        throw std::runtime_error("BondHarmonicRestrain: use a new evaluator after adding atoms");

    const auto invalid = internal::resolve_bonds(ctx, cache_, k_.size(), "supply K for every zero-based bond type");
    cache_.require_complete(ctx, "BondHarmonicRestrain", invalid);
    const auto tags = f.span(kAtom_tag);
    const md::ResolveView view(ctx);
    const auto local = internal::local_partner(ctx, view);
    if (f.meta.get(kTagIndex).size() != n)
        throw std::runtime_error("BondHarmonicRestrain: provide a complete index of unique atom tags");
    for (int i = 0; i < f.nlocal(); ++i)
    {
        if (local(tags[i]) != i)
            throw std::runtime_error("BondHarmonicRestrain: provide unique indexed atom tags");
    }

    if (!units_)
    {
        capture(f);
        scales_ = ctx.runtime.units.reference();
    }
    else
    {
        for (int i = 0; i < f.nlocal(); ++i)
        {
            const auto tag = tags[i];
            if (index_.empty())
            {
                const auto offset = static_cast<std::uint64_t>(tag) - static_cast<std::uint64_t>(first_tag_);
                if (offset >= reference_.size())
                    throw std::runtime_error("BondHarmonicRestrain: use atom tags present in the reference");
                rows_[i] = static_cast<int>(offset);
            }
            else
            {
                const auto it = index_.find(tag);
                if (it == index_.end())
                    throw std::runtime_error("BondHarmonicRestrain: use atom tags present in the reference");
                rows_[i] = it->second;
            }
        }
    }
    update_lengths(f);
    cache_.mark_built(ctx);
    units_ = ctx.runtime.units.name();
}

void BondHarmonicRestrain::capture(const Frame& f)
{
    const auto tags = f.span(kAtom_tag);
    const auto x = f.span(kAtom_x);
    const auto y = f.span(kAtom_y);
    const auto z = f.span(kAtom_z);
    reference_.resize(f.nlocal());
    first_tag_ = f.nlocal() ? tags[0] : 0;
    bool consecutive = true;
    for (int i = 0; i < f.nlocal(); ++i)
    {
        const auto offset = static_cast<std::uint64_t>(tags[i]) - static_cast<std::uint64_t>(first_tag_);
        consecutive &= offset == static_cast<std::uint64_t>(i);
        reference_[i] = {x[i], y[i], z[i]};
        rows_[i] = i;
    }
    // Consecutive reference tags need no hash table, even after a row permutation.
    if (!consecutive)
        index_ = f.meta.get(kTagIndex);
}

void BondHarmonicRestrain::update_lengths(const Frame& frame)
{
    lengths_.resize(cache_.flat.size() / 3);
    for (std::size_t t = 0; t < lengths_.size(); ++t)
    {
        const auto& a = reference_[rows_[cache_.flat[3 * t]]];
        const auto& b = reference_[rows_[cache_.flat[3 * t + 1]]];
        double dx = a[0] - b[0];
        double dy = a[1] - b[1];
        double dz = a[2] - b[2];
        frame.box.min_image(dx, dy, dz);
        lengths_[t] = std::sqrt(dx * dx + dy * dy + dz * dz);
    }
    box_revision_ = frame.box.revision();
}

void BondHarmonicRestrain::compute(const LaunchContext& ctx)
{
    if (cache_.stale(ctx))
    {
        resolve(ctx);
    }
    else if (ctx.frame.box.revision() != box_revision_)
    {
        update_lengths(ctx.frame);
    }
    internal::harmonic_stretch(ctx, cache_, cache_.rows, k_, [&](std::ptrdiff_t t, int) { return lengths_[t]; });
}

void BondHarmonicRestrain::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
