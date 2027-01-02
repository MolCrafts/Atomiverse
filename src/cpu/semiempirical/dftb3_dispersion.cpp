/// @file cpu/semiempirical/dftb3_dispersion.cpp
#include "atomiverse/cpu/semiempirical/internal/dftb3_dispersion.h"

#include <algorithm>
#include <cmath>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"

namespace ATV::cpu::semiempirical
{
void DFTB3::set_dispersion(std::optional<DftbD3> d3)
{
    if (d3)
    {
        if (sk_set_ != DftbSkSet::ThreeOb)
            throw std::invalid_argument("DFTB3: D3 requires ThreeOb");
        if (d3->periodic != (boundary_ == DftbBoundary::lattice))
            throw std::invalid_argument("DFTB3: match periodic D3 to the lattice boundary");
        if (!(d3->cutoff > 0) || !std::isfinite(d3->cutoff))
            throw std::invalid_argument("DFTB3: D3 cutoff must be finite and positive");
        for (double parameter : {d3->s6, d3->s8, d3->a1, d3->a2})
        {
            if (!std::isfinite(parameter))
                throw std::invalid_argument("DFTB3: D3 damping parameters must be finite");
        }
    }
    dispersion_ = d3;
    workspace_.reset();
    clear_results_();
}

namespace internal
{
namespace
{
// Only the ATM radii come from the compact table. The full-list kernel
// interpolates C6 directly from the molecular reference for all CHNO pairs.
const dispersion::D3Params& radii()
{
    static const dispersion::D3Params params;
    return params;
}
} // namespace

Dftb3Dispersion::Dftb3Dispersion(const Frame& frame, DftbD3 d3, double to_angstrom)
    : d3_(d3), scale_(to_angstrom), positions_(frame.nlocal())
{
    const int n = frame.nlocal();
    (void)radii();
    (void)gpw::d3_molecular_reference();
    sum_.resize(n);
    double heights[3]{};
    if (d3.periodic)
    {
        for (int a = 0; a < 3; ++a)
        {
            heights[a] = frame.box.face_height(a) * scale_ * units::kAngstromInBohr;
            if (!frame.box.periodic()[a] || !(heights[a] > 0) || !std::isfinite(heights[a]))
                throw std::invalid_argument("DFTB3 D3 needs a fully periodic cell");
        }
        reserve_images(frame);
    }
    else
    {
        owned_.inum = owned_.n_rows = n;
        owned_.firstneigh.resize(n);
        owned_.numneigh.resize(n);
        owned_.neighbors.resize(static_cast<std::size_t>(n) * n);
        seen_.resize(n);
    }
    if (d3.three_body)
        atm_.resize(n, d3.periodic ? heights : nullptr, std::min(40., d3.cutoff * units::kAngstromInBohr));
}

void Dftb3Dispersion::reserve_images(const Frame& frame)
{
    if (d3_.periodic && scale_ != 1.)
    {
        positions_.box = Box(frame.box.cell() * scale_, frame.box.periodic());
        positions_.grow(frame.capacity());
    }
}

void Dftb3Dispersion::collect_owners(const LaunchContext& ctx)
{
    const auto& list = *ctx.runtime.md.full_pair_list;
    if (list.n_rows < owned_.inum || list.inum != owned_.inum)
        throw std::runtime_error("DFTB3 D3 requires a full NeighborList for all owned atoms");
    std::ranges::fill(seen_, -1);
    int count = 0;
    for (int i = 0; i < owned_.inum; ++i)
    {
        owned_.firstneigh[i] = count;
        for (int k = 0; k < list.numneigh[i]; ++k)
        {
            const int row = list.neighbors[list.firstneigh[i] + k];
            const int j = row < owned_.inum ? row : ctx.runtime.md.image_owner[row];
            if (j != i && seen_[j] != i)
            {
                seen_[j] = i;
                owned_.neighbors[count++] = j;
            }
        }
        owned_.numneigh[i] = count - owned_.firstneigh[i];
    }
    owned_.total_pairs = count;
}

const gpw::D3Result& Dftb3Dispersion::evaluate(const LaunchContext& ctx, std::span<const int> species, bool gradients)
{
    // Validate coverage and image ownership before borrowing the provider's rows.
    const DftbImages images(ctx, d3_.cutoff / scale_);
    const auto sum = [&](const LaunchContext& rows) -> const gpw::D3Result& {
        return sum_.evaluate(rows, species, radii(), d3_.cutoff * units::kAngstromInBohr, d3_.s6, d3_.s8, d3_.a1,
                             d3_.a2, d3_.three_body ? &atm_ : nullptr, gradients);
    };
    if (scale_ == 1. && (d3_.periodic || !ctx.frame.nghost()))
        return sum(ctx);
    const int ghosts = d3_.periodic ? ctx.frame.nghost() : 0;
    positions_.set_nghost(ghosts);
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        const auto src = ctx.frame.span(key);
        auto dst = positions_.span(key);
        for (int i = 0; i < positions_.n_total(); ++i)
            dst[i] = src[i] * scale_;
    }
    if (d3_.periodic)
        return sum({ctx.runtime, positions_});
    collect_owners(ctx);
    Context open;
    open.md.full_pair_list = &owned_;
    return sum({open, positions_});
}
} // namespace internal
} // namespace ATV::cpu::semiempirical
