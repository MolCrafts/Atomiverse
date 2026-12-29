#include "atomiverse/cpu/dynamics/dipole_electrode_joint.h"

#include "atomiverse/cpu/neighbor/pair_list.h"

namespace ATV::cpu::md
{
namespace
{
// The initial charges need not be neutral. Only geometry sets the resolution.
double open_span(const Frame& frame, const StorageReal* z, std::vector<double>& height)
{
    const auto image = frame.span(kAtom_image);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        height[i] = z[i] + frame.box.cell()(2, 2) * image(i, 2);
        if (!std::isfinite(height[i]))
            throw std::invalid_argument("joint slab requires finite open heights");
    }
    const auto [low, high] = std::ranges::minmax(height);
    return high - low;
}
} // namespace

std::span<const GhostField> DipoleElectrodeJoint::declare_ghosts() const
{
    static constexpr GhostField fields[]{GhostField::read_each_step(kAtom_x, "joint slab"),
                                         GhostField::read_each_step(kAtom_y, "joint slab"),
                                         GhostField::read_each_step(kAtom_z, "joint slab")};
    if (boundary() != Boundary::slab)
        return {};
    return fields;
}

void DipoleElectrodeJoint::prepare_slab_(const Frame& frame, Slab& slab) const
{
    // The list retains multiple planar images, so only check the geometry here.
    longrange::internal::validate_slab(frame.box.is_orthorhombic(), frame.nlocal(), cell_[0], cell_[1], cell_[2], 0);
    const auto n = static_cast<size_t>(frame.nlocal());
    slab.height.resize(n);
    slab.span = open_span(frame, frame.span(kAtom_z), slab.height) + 1 / beta_;
    slab.grid.emplace(cell_[0], cell_[1], slab.span, beta_, slab.accuracy);
    slab.normal.resize(n * slab.grid->nodes.size());
    slab.zero_real.resize(slab.normal.size());
    slab.planar.resize(n * slab.grid->modes.size());
}

void DipoleElectrodeJoint::refresh_slab_(const LaunchContext& ctx, Slab& slab, Spans& s) const
{
    const auto& md = ctx.runtime.md;
    s.list = md.pair_list;
    if (!s.list || s.list->inum != s.n || !(s.list->cutoff >= cutoff_))
        throw std::runtime_error("joint slab needs a half NeighborList covering the real cutoff");
    if (ctx.frame.nghost() > 0)
    {
        if (!md.image_owner || md.image_owner_rows != ctx.frame.n_total())
            throw std::runtime_error("joint slab requires single-rank image owners");
        s.owner = md.image_owner;
    }
    if (!slab.grid || open_span(ctx.frame, s.z, slab.height) > slab.span)
        throw std::runtime_error("rebuild joint slab after increasing the occupied z span");
    s.height = slab.height.data();

    // Factor exp(i K.r) so both reciprocal passes share O(N (modes + nodes)) phases.
    const auto& grid = *slab.grid;
    for (size_t j = 0; j < grid.nodes.size(); ++j)
    {
        for (int i = 0; i < s.n; ++i)
        {
            const double angle = grid.nodes[j].t * (s.height[i] - s.height[0]);
            slab.normal[j * s.n + i] = std::polar(1., angle);
            // At G=0 neutrality permits subtracting 1 from charge phases only.
            const double half = std::sin(.5 * angle);
            slab.zero_real[j * s.n + i] = -2 * half * half;
        }
    }
    for (size_t m = 0; m < grid.modes.size(); ++m)
    {
        const auto& g = grid.modes[m];
        for (int i = 0; i < s.n; ++i)
            slab.planar[m * s.n + i] = std::polar(1., g.x * s.x[i] + g.y * s.y[i]);
    }
}
} // namespace ATV::cpu::md
