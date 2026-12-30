#include "atomiverse/cpu/potentials/pair_e3b.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu
{
// Tainter et al., doi:10.1063/1.3587053 and 10.1021/acs.jctc.5b00117.
// Published energies are kJ/mol. Keep them unchanged across driver builds.
PairE3B::PairE3B(int oxygen, int hydrogen, int preset)
    : PairE3B(oxygen, hydrogen, preset == 2011 ? 1745.7 : 150., preset == 2011 ? -4565. : -1005.,
              preset == 2011 ? 7606.8 : 1880., preset == 2011 ? 2349000. : 453000., 1.907, 4.872, 5., 5.2, 5.2,
              1.01 * .9572)
{
    if (preset != 2011 && preset != 2015)
        throw std::invalid_argument("E3B preset must be 2011 or 2015");
    preset_ = preset;
}

PairE3B::PairE3B(int oxygen, int hydrogen, double ea, double eb, double ec, double e2, double k3, double k2, double rs,
                 double rc3, double rc2, double bond_bound)
    : PairPotential(std::max(rc2, rc3 + bond_bound)), oxygen_(oxygen), hydrogen_(hydrogen), ea_(ea), eb_(eb), ec_(ec),
      e2_(e2), k3_(k3), k2_(k2), rs_(rs), rc3_(rc3), rc2_(rc2), bound_(bond_bound)
{
    if (oxygen < 0 || hydrogen < 0 || oxygen == hydrogen)
        throw std::invalid_argument("E3B needs distinct nonnegative oxygen and hydrogen types");
    for (double value : {ea, eb, ec, e2, k3, k2, rs, rc3, rc2, bond_bound, rc3 + bond_bound})
    {
        if (!std::isfinite(value))
            throw std::invalid_argument("E3B coefficients and reach must be finite");
    }
    if (k3 < 0 || k2 < 0 || rs <= 0 || rs >= rc3 || rc2 <= 0 || bond_bound <= 0)
        throw std::invalid_argument("E3B needs nonnegative decays, 0 < rs < rc3, positive rc2 and bond_bound");
}

void PairE3B::build(const BuildContext& ctx)
{
    if (multi_rank_dd(ctx.runtime))
        throw std::invalid_argument("E3B requires local execution");
    if (preset_)
    {
        const auto& u = ctx.runtime.units;
        if (u.style != units::Style::real && u.style != units::Style::metal)
        {
            throw std::invalid_argument(
                "E3B presets require real or metal units, otherwise supply explicit coefficients");
        }
        scale_ = (1000. / units::avogadro) / u.physical().energy().scale;
    }
    const int n = ctx.frame.nlocal();
    tags_.resize_tags(n);
    tags_.sites_source_ = nullptr;
    waters_.resize(n);
    // Space for 32 neighbours per water on average (half list). Denser
    // environments replay the uncached suffix without a coordination limit.
    const auto count = static_cast<std::size_t>(n) / 3;
    if (count > cache_.max_size() / 16)
        throw std::length_error("E3B water pair cache too large");
    cache_.reserve(16 * count);
}

// Each oxygen pair tests four contacts. Keep the temporary O-H vectors in registers.
[[gnu::always_inline]] inline PairE3B::Contact PairE3B::contact(const Vec3& d) const
{
    const double q2 = d.norm_squared();
    if (q2 >= rc3_ * rc3_)
        return {};
    if (!(q2 > 0))
        throw std::runtime_error("E3B needs distinct finite intermolecular O-H positions");
    const double q = std::sqrt(q2);
    const double w = std::exp(-k3_ * q);
    if (q <= rs_)
        return {w, k3_ * w / q};
    const double u = (q - rs_) / (rc3_ - rs_);
    const double s = (1 - u) * (1 - u) * (1 + 2 * u);
    const double ds = -6 * u * (1 - u) / (rc3_ - rs_);
    return {w * s, w * (k3_ * s - ds) / q};
}

void PairE3B::prepare_sites(const Frame& f, const PairList& list, const Positions& positions)
{
    const int n = f.nlocal();
    tags_.resolve(f, n, oxygen_, hydrogen_, &list, "E3B");
    const auto [x, y, z] = positions;
    for (int i = 0; i < n; ++i)
    {
        if (!tags_.is_O_[i])
            continue;
        auto& w = waters_[i];
        w.accepted = 0;
        for (int h = 0; h < 2; ++h)
        {
            w.donated[h] = 0;
            auto& d = w.bond[h];
            const int j = h == 0 ? tags_.h1_[i] : tags_.h2_[i];
            d = Vec3{x[j] - x[i], y[j] - y[i], z[j] - z[i]};
            f.box.min_image(d.x(), d.y(), d.z());
            if (!(d.norm_squared() > 0 && d.norm_squared() <= bound_ * bound_))
                throw std::runtime_error("E3B requires 0 < O-H length <= bond_bound, check tags and geometry");
        }
    }
}

// A half-list entry names a shifted image. Only its owner carries
// molecular identity. A cursor can start partway through a centre row.
template <typename Visit>
void PairE3B::for_each_pair(const LaunchContext& ctx, const Positions& positions, Cursor start,
                            const Visit& visit) const
{
    const auto& f = ctx.frame;
    const int n = f.nlocal();
    const auto& mdctx = ctx.runtime.md;
    const auto& list = *mdctx.pair_list;
    const auto [x, y, z] = positions;
    for (int ii = start.row; ii < list.inum; ++ii)
    {
        const int i = list.ilist[ii];
        if (!tags_.is_O_[i])
            continue;
        const int first = list.firstneigh[i];
        for (int k = ii == start.row ? start.offset : 0; k < list.numneigh[i]; ++k)
        {
            const int row = list.neighbors[first + k];
            const int j = row < n ? row : mdctx.image_owner[row];
            if (j < 0 || j >= n)
                throw std::runtime_error("E3B cannot resolve periodic image owner");
            if (tags_.is_O_[j])
                visit(Cursor{ii, k}, i, j, Vec3{x[i] - x[row], y[i] - y[row], z[i] - z[row]});
        }
    }
}

void PairE3B::compute(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const auto& mdctx = ctx.runtime.md;
    if (!mdctx.pair_list || mdctx.pair_list->cutoff < neighbor_cutoff())
        throw std::runtime_error("E3B needs a NeighborList covering neighbor_cutoff()");
    if (f.nghost() && (!mdctx.image_owner || mdctx.image_owner_rows != f.n_total()))
        throw std::runtime_error("E3B needs local owners for periodic images");
    const auto& list = *mdctx.pair_list;
    const Positions positions{f.span(kAtom_x).data(), f.span(kAtom_y).data(), f.span(kAtom_z).data()};
    prepare_sites(f, list, positions);
    md::PairTotals totals;
    auto fx = f.span(kAtom_fx);
    auto fy = f.span(kAtom_fy);
    auto fz = f.span(kAtom_fz);
    auto tally = [&](int i, int j, const Vec3& d, double factor) {
        const auto force = d * factor;
        if (ctx.forces_requested)
        {
            fx[i] += force.x();
            fy[i] += force.y();
            fz[i] += force.z();
            fx[j] -= force.x();
            fy[j] -= force.y();
            fz[j] -= force.z();
        }
        if (ctx.stress_requested)
            totals.virial.add_pair(d.x(), d.y(), d.z(), force.x(), force.y(), force.z());
    };

    two_body_ = donor_ = chain_ = acceptor_ = 0;
    // i accepts from j. Subtract this partner image's contacts from the
    // site sums. Other images can supply the third water. Each product is
    // visited twice for energy, once at each differentiated contact.
    auto apply = [&](int i, int j, const Vec3& d, const Contact* ij, const Contact* ji) {
        const auto& wi = waters_[i];
        const auto& wj = waters_[j];
        const double pij = ij[0].weight + ij[1].weight;
        const double pji = ji[0].weight + ji[1].weight;
        const double b = eb_ * scale_ * ((wj.accepted - pji) + (wi.donated[0] + wi.donated[1] - pji));
        const double c = ec_ * scale_ * (wi.accepted - pij);
        chain_ += .5 * pij * b;
        acceptor_ += .5 * pij * c;
        for (int h = 0; h < 2; ++h)
        {
            if (ij[h].weight == 0)
                continue;
            const double a = ea_ * scale_ * (wj.donated[1 - h] - ij[1 - h].weight);
            donor_ += .5 * ij[h].weight * a;
            tally(i, h == 0 ? tags_.h1_[j] : tags_.h2_[j], d - wj.bond[h], (a + b + c) * ij[h].gradient);
        }
    };

    cache_.clear();
    auto scatter = [&](const WaterPair& pair) {
        const auto& r = pair.displacement;
        const Vec3 d{r[0], r[1], r[2]};
        apply(pair.i, pair.j, d, pair.forward, pair.reverse);
        apply(pair.j, pair.i, d * -1, pair.reverse, pair.forward);
    };
    Cursor suffix{list.inum, 0};
    const double reach = rc3_ + bound_;
    bool replay = false;
    auto process = [&](Cursor cursor, int i, int j, const Vec3& d) {
        const double r2 = d.norm_squared();
        if (!(r2 > 0))
            throw std::runtime_error("E3B needs distinct finite oxygen positions");
        auto& wi = waters_[i];
        if (!replay && r2 < rc2_ * rc2_)
        {
            const double r = std::sqrt(r2);
            const double e = e2_ * scale_ * std::exp(-k2_ * r);
            two_body_ += e;
            tally(i, j, d, k2_ * e / r);
        }
        if (r2 >= reach * reach)
            return;
        auto& wj = waters_[j];
        const auto reverse = d * -1;
        const WaterPair pair{i,
                             j,
                             {d.x(), d.y(), d.z()},
                             {contact(d - wj.bond[0]), contact(d - wj.bond[1])},
                             {contact(reverse - wi.bond[0]), contact(reverse - wi.bond[1])}};
        const double pij = pair.forward[0].weight + pair.forward[1].weight;
        const double pji = pair.reverse[0].weight + pair.reverse[1].weight;
        if (pij + pji == 0)
            return;
        if (replay)
        {
            scatter(pair);
            return;
        }
        wi.accepted += pij;
        wj.accepted += pji;
        for (int h = 0; h < 2; ++h)
        {
            wj.donated[h] += pair.forward[h].weight;
            wi.donated[h] += pair.reverse[h].weight;
        }
        if (cache_.size() < cache_.capacity())
        {
            cache_.push_back(pair);
        }
        else if (suffix.row == list.inum)
        {
            suffix = cursor;
        }
    };
    for_each_pair(ctx, positions, {0, 0}, process);
    for (const auto& pair : cache_)
        scatter(pair);
    if (suffix.row < list.inum)
    {
        replay = true;
        for_each_pair(ctx, positions, suffix, process);
    }
    totals.energy = two_body_ + donor_ + chain_ + acceptor_;
    totals.flush_to(ctx);
}
} // namespace ATV::cpu
