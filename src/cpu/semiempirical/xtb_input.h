/// @file src/cpu/semiempirical/xtb_input.h
/// @brief Preserve the supplied molecular geometry through a one-pass evaluation.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/units/frame.h"
#include "dftb_molecular_rows.h"
#include "xtb_cutoff.h"

#include <algorithm>
#include <vector>

namespace ATV::cpu::semiempirical::internal
{
// Evaluate wraps owned rows for the list. Adding the cell translation back
// can lose low bits, so restore the exact coordinates after all consumers
// have finished. Dynamics and displacement drivers own their own geometry.
class XtbInput
{
  public:
    void save(const BuildContext& ctx)
    {
        if (!ctx.runtime.exec.runtime || ctx.runtime.exec.runtime->active_kind() != PhaseKind::Evaluate)
            return;
        const auto& frame = ctx.frame;
        const auto n = static_cast<std::size_t>(frame.nlocal());
        positions_.reserve(3 * n);
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            const auto* data = frame.span(key).data();
            positions_.insert(positions_.end(), data, data + n);
        }
        if (frame.has("atoms", "image") && !frame.block("atoms").unset("image"))
        {
            const auto* flags = frame.span(kAtom_image).data();
            images_.assign(flags, flags + 3 * n);
        }
    }

    // The list is in run units. A converted single point retains the original
    // frame, indexed by tag. Otherwise use the stable pre-wrap Evaluate rows
    // or the current coordinates of a moving molecule.
    void check(const LaunchContext& ctx, const MolecularRows::Owners& rows, double length,
               std::span<Gfn2Position> points) const
    {
        const auto* source = ctx.runtime.exec.input_geometry;
        const Frame& frame = source ? *source : ctx.frame;
        const auto n = points.size();
        double position_scale = 1.;
        double cutoff_scale = 1.;
        if (source)
        {
            const auto from =
                units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
            position_scale = units::convert(1., from.length(), units::PhysicalUnits::from_style("electronic").length());
            cutoff_scale = length;
        }
        if (!source && !positions_.empty())
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                points[i] = {{positions_[i], positions_[n + i], positions_[2 * n + i]}};
                if (!images_.empty())
                    std::copy_n(images_.data() + 3 * i, 3, points[i].image.begin());
            }
        }
        else
        {
            const auto x = frame.span(kAtom_x);
            const auto y = frame.span(kAtom_y);
            const auto z = frame.span(kAtom_z);
            const auto* tags = source ? std::as_const(ctx.frame).span(kAtom_tag).data() : nullptr;
            const auto* index = source ? &source->meta.get(kTagIndex) : nullptr;
            const auto* flags = frame.has("atoms", "image") && !frame.block("atoms").unset("image")
                                    ? frame.span(kAtom_image).data()
                                    : nullptr;
            for (int i = 0; i < ctx.frame.nlocal(); ++i)
            {
                const int row = index ? index->at(tags[i]) : i;
                points[i] = {{x[row], y[row], z[row]}};
                if (flags)
                    std::copy_n(flags + 3 * static_cast<std::size_t>(row), 3, points[i].image.begin());
            }
        }
        const double cutoff = ctx.runtime.md.full_pair_list->cutoff;
        if (!std::isfinite(cutoff) || cutoff <= 0.)
            throw std::runtime_error("xTB requires a finite positive NeighborList cutoff");
        const XtbCutoff reach(cutoff, cutoff_scale);
        for (int i = 0; i < ctx.frame.nlocal(); ++i)
        {
            for (int j : rows.upper(i))
            {
                if (!reach.contains(points[i], points[j], frame.box, position_scale))
                    throw std::runtime_error("xTB: increase the full NeighborList cutoff to cover the entire molecule");
            }
        }
    }

    void restore(Frame& frame) const
    {
        if (positions_.empty() || positions_.size() != 3 * static_cast<std::size_t>(frame.nlocal()))
            return;
        const int n = frame.nlocal();
        auto first = positions_.begin();
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            std::copy_n(first, n, frame.span(key).data());
            first += n;
        }
        if (images_.empty())
        {
            std::fill_n(frame.span(kAtom_image).data(), positions_.size(), ImageInt{0});
            frame.block("atoms").mark_unset("image");
        }
        else
        {
            std::ranges::copy(images_, frame.span(kAtom_image).data());
        }
    }

  private:
    std::vector<StorageReal> positions_;
    std::vector<ImageInt> images_;
};
} // namespace ATV::cpu::semiempirical::internal
