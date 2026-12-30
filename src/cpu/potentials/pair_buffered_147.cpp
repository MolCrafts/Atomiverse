#include "atomiverse/cpu/potentials/pair_buffered_147.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu
{
PairBuffered147::PairBuffered147(const std::map<int, std::vector<double>>& coeffs, double cutoff, double bond_bound,
                                 std::optional<double> taper, std::array<double, 4> special,
                                 const std::map<std::pair<int, int>, std::array<double, 2>>& overrides)
    : PairPotential(cutoff), cutoff_(cutoff), bound_(bond_bound), onset_(taper.value_or(.9 * cutoff)),
      special_(special), coeffs_(coeffs), overrides_(overrides)
{
    if (coeffs.empty() || !(onset_ > 0 && onset_ < cutoff && bound_ > 0 && std::isfinite(bound_)))
        throw std::invalid_argument("Buffered147 needs coefficients, 0 < taper < cutoff and positive bond_bound");
    for (double s : special)
    {
        if (!(std::isfinite(s) && s >= 0))
            throw std::invalid_argument("Buffered147 special weights must be finite and nonnegative");
    }
    for (const auto& [id, c] : coeffs)
    {
        if (id < 0 || (c.size() != 2 && c.size() != 3) || !(c[0] > 0 && c[1] >= 0) ||
            !std::ranges::all_of(c, [](double x) { return std::isfinite(x); }))
        {
            throw std::invalid_argument(
                "Buffered147 needs nonnegative type IDs and finite (diameter > 0, depth >= 0[, reduction])");
        }
        const double k = c.size() == 3 ? c[2] : 0;
        if (k < 0 || k > 1)
            throw std::invalid_argument("Buffered147 reduction must lie in [0,1]");
        classes_.emplace(id, static_cast<int>(shifts_.size()));
        shifts_.push_back(k == 0 ? 0 : 1 - k);
    }
    // Each site moves by at most bound * (1-k), including across a periodic face.
    set_pair_cutoff_(cutoff + 2 * (*std::ranges::max_element(shifts_) * bound_));
    if (!std::isfinite(pair_cutoff()))
        throw std::invalid_argument("Buffered147 needs a finite neighbor cutoff");
    for (const auto& [ids, values] : overrides)
    {
        const auto [i, j] = ids;
        if (!classes_.contains(i) || !classes_.contains(j) || (i != j && overrides.contains({j, i})) ||
            !(values[0] > 0 && values[1] >= 0 && std::isfinite(values[0]) && std::isfinite(values[1])))
        {
            throw std::invalid_argument(
                "Buffered147 overrides require unique known pairs and finite positive R, nonnegative depth");
        }
    }
    for (const auto& [i, a] : coeffs)
    {
        for (const auto& [j, b] : coeffs)
        {
            const double aa = a[0] * a[0];
            const double bb = b[0] * b[0];
            double r = (aa * a[0] + bb * b[0]) / (aa + bb);
            const double sum = std::sqrt(a[1]) + std::sqrt(b[1]);
            double e = sum == 0 ? 0 : 4 * a[1] * b[1] / (sum * sum);
            auto it = overrides.find({i, j});
            if (it == overrides.end())
                it = overrides.find({j, i});
            if (it != overrides.end())
            {
                r = it->second[0];
                e = it->second[1];
            }
            const double r3 = r * r * r;
            const double r7 = r3 * r3 * r;
            const double numerator = e * std::pow(1.07, 7) * r7;
            if (!(r7 > 0 && std::isfinite(numerator)))
                throw std::invalid_argument("Buffered147 mixed coefficients out of range");
            table_.push_back({.07 * r, .12 * r7, numerator});
        }
    }
}

std::span<const GhostField> PairBuffered147::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_each_step(kAtom_x, "Buffered147"),
                                          GhostField::read_each_step(kAtom_y, "Buffered147"),
                                          GhostField::read_each_step(kAtom_z, "Buffered147")};
    return fields;
}

void PairBuffered147::build(const BuildContext& ctx)
{
    if (multi_rank_dd(ctx.runtime))
        throw std::invalid_argument("Buffered147 requires local execution");
    const auto& frame = ctx.frame;
    if (frame.has_bonded() &&
        (special_ != std::array<double, 4>{1, 1, 1, 1} || std::ranges::any_of(shifts_, [](double s) { return s > 0; })))
    {
        const auto bonds = frame.span(kAtom_num_bond);
        const auto counts = frame.span(kAtom_nspecial);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            if (bonds[i] && !counts(i, 0))
            {
                throw std::invalid_argument(
                    "Buffered147 requires Frame::build_special_list() after adding or changing bonds");
            }
        }
    }
    sites_.resize(frame.capacity());
    marks_.resize(frame.capacity());
}

// Rebind every step so a sort, a changed bond graph or a different Frame
// cannot leave stale parent rows. Only parent bonds need minimum imaging.
void PairBuffered147::prepare(const Frame& f)
{
    const int n = f.nlocal();
    const auto& owners = f.meta.get(kTagIndex);
    const bool bonded = f.has_bonded();
    const auto tags = f.span(kAtom_tag);
    const auto types = f.span(kAtom_type);
    const auto counts = f.span(kAtom_nspecial);
    const auto partners = f.span(kAtom_special);
    const auto x = f.span(kAtom_x);
    const auto y = f.span(kAtom_y);
    const auto z = f.span(kAtom_z);
    if (static_cast<std::size_t>(n) > sites_.size())
        throw std::runtime_error("Buffered147 needs a rebuild after increasing atom capacity");
    for (int i = 0; i < n; ++i)
    {
        if (tags[i] < 0 || !owners.contains(tags[i]) || owners.at(tags[i]) != i)
            throw std::invalid_argument("Buffered147 needs unique nonnegative tags and a current tag index");
        const auto it = classes_.find(types[i]);
        if (it == classes_.end())
            throw std::invalid_argument("Buffered147 needs coefficients for every atoms.type_id");
        auto& s = sites_[i];
        s = {Vec3::zeros(), Vec3::zeros(), i, it->second, 0};
        marks_[i] = {-1, 1};
        const double shift = shifts_[s.type];
        if (shift == 0)
            continue;
        if (!bonded)
            throw std::invalid_argument("Buffered147 reduction requires Frame bonds");
        if (counts(i, 0) != 1)
            continue;
        const int p = owners.at(partners(i, 0));
        if (p < 0 || p >= n || p == i)
            throw std::invalid_argument("Buffered147 needs a local bonded parent");
        Vec3 d{x[p] - x[i], y[p] - y[i], z[p] - z[i]};
        f.box.min_image(d.x(), d.y(), d.z());
        if (!(d.norm_squared() > 0 && d.norm_squared() <= bound_ * bound_))
            throw std::invalid_argument("Buffered147 requires 0 < reduced bond length <= bond_bound");
        s.offset = d * shift;
        s.parent = p;
        s.shift = shift;
    }
}

// Stamp by owner rather than copying the neighbor list. One O(N) buffer
// handles arbitrary coordination, fractional scales and every periodic image.
void PairBuffered147::mark_shells(int i, int n, Span<const int> counts, Span<const TagInt> partners,
                                  const TagIndex& owners)
{
    const auto resolve = [&](TagInt tag) {
        const auto it = owners.find(tag);
        if (it == owners.end() || it->second < 0 || it->second >= n)
            throw std::invalid_argument("Buffered147 requires local special-bond endpoints");
        return it->second;
    };
    // Mark distance four first. A shorter path wins even when its scale is one.
    if (special_[3] != 1)
    {
        for (int k = counts(i, 1); k < counts(i, 2); ++k)
        {
            const int p = resolve(partners(i, k));
            for (int h = 0; h < counts(p, 0); ++h)
            {
                const int q = resolve(partners(p, h));
                if (q != i)
                    marks_[q] = {i, special_[3]};
            }
        }
    }
    int k = 0;
    for (int tier = 0; tier < 3; ++tier)
    {
        for (; k < counts(i, tier); ++k)
            marks_[resolve(partners(i, k))] = {i, special_[tier]};
    }
}

namespace
{
// Halgren, JACS 114 (1992), 7827. A = epsilon (1.07 R / (r + delta))^7,
// B = 1.12 R^7 / (r^7 + gamma). Return switched U = A(B-2) and -U'/r.
// The scalar tail and full batches use the same expression and list-order sums.
template <class T>
auto buffered(T r2, T delta, T gamma, T numerator, double onset, double inverse_width)
{
    using std::max;
    using std::sqrt;
    const T r = sqrt(r2);
    const T inv = 1. / (r + delta);
    const T inv3 = inv * inv * inv;
    const T a = numerator * inv3 * inv3 * inv;
    const T r6 = r2 * r2 * r2;
    const T den = 1. / (r6 * r + gamma);
    const T b = (1.12 / .12) * gamma * den;
    const T u = a * (b - 2.);
    const T t = max(T(0.), (r - onset) * inverse_width);
    const T s = 1. - t * t * t * (10. + t * (6. * t - 15.));
    const T ds = -30. * inverse_width * t * t * (1. - t) * (1. - t);
    const T factor = (7. * s * (u * inv + a * b * r6 * den) - ds * u) / r;
    return std::pair{u * s, factor};
}

struct Contacts
{
    int owner[md::kPairChunk];
    double dx[md::kPairChunk], dy[md::kPairChunk], dz[md::kPairChunk];
    double r2[md::kPairChunk], delta[md::kPairChunk], gamma[md::kPairChunk], numerator[md::kPairChunk];
    double energy[md::kPairChunk], factor[md::kPairChunk];

    void evaluate(int count, double onset, double inverse_width)
    {
        using B = xsimd::batch<double>;
        constexpr int width = static_cast<int>(B::size);
        int k = 0;
        for (; k + width <= count; k += width)
        {
            const auto [u, g] =
                buffered(B::load_unaligned(r2 + k), B::load_unaligned(delta + k), B::load_unaligned(gamma + k),
                         B::load_unaligned(numerator + k), onset, inverse_width);
            u.store_unaligned(energy + k);
            g.store_unaligned(factor + k);
        }
        for (; k < count; ++k)
        {
            const auto [u, g] = buffered(r2[k], delta[k], gamma[k], numerator[k], onset, inverse_width);
            energy[k] = u;
            factor[k] = g;
        }
    }
};
} // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one half-list walk over displaced sites
void PairBuffered147::compute(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const int n = f.nlocal();
    const auto& list = md::PairLoop::covering_list(ctx, neighbor_cutoff() * neighbor_cutoff(), "Buffered147");
    const auto& runtime = ctx.runtime.md;
    if (f.nghost() && (!runtime.image_owner || runtime.image_owner_rows != f.n_total()))
        throw std::runtime_error("Buffered147 needs local owners of periodic images");
    prepare(f);
    const StorageReal* x = f.span(kAtom_x).data();
    const StorageReal* y = f.span(kAtom_y).data();
    const StorageReal* z = f.span(kAtom_z).data();
    const double rc2 = cutoff_ * cutoff_;
    md::PairTotals totals;
    const auto counts = std::as_const(f).span(kAtom_nspecial);
    const auto partners = std::as_const(f).span(kAtom_special);
    const auto& owners = f.meta.get(kTagIndex);
    Contacts c;
    for (int ii = 0; ii < list.inum; ++ii)
    {
        const int i = list.ilist[ii];
        mark_shells(i, n, counts, partners, owners);
        const auto& center = sites_[i];
        const auto* row = table_.data() + center.type * shifts_.size();
        const Vec3 pos = Vec3{x[i], y[i], z[i]} + center.offset;
        Vec3 sum = Vec3::zeros();
        const int first = list.firstneigh[i];
        const int end = first + list.numneigh[i];
        for (int begin = first; begin < end;)
        {
            const int stop = begin + std::min(md::kPairChunk, end - begin);
            int count = 0;
            for (; begin < stop; ++begin)
            {
                const int image = list.neighbors[begin];
                const int j = image < n ? image : runtime.image_owner[image];
                if (j < 0 || j >= n)
                    throw std::runtime_error("Buffered147 cannot resolve image owner");
                const auto& partner = sites_[j];
                const double dx = pos.x() - (x[image] + partner.offset.x());
                const double dy = pos.y() - (y[image] + partner.offset.y());
                const double dz = pos.z() - (z[image] + partner.offset.z());
                const double r2 = dx * dx + dy * dy + dz * dz;
                const auto& entry = row[partner.type];
                const double numerator = entry.numerator * (marks_[j].center == i ? marks_[j].scale : 1.);
                if (numerator == 0)
                    continue;
                if (!(r2 > 0))
                    throw std::runtime_error("Buffered147 requires distinct finite interacting sites");
                c.dx[count] = dx;
                c.dy[count] = dy;
                c.dz[count] = dz;
                c.r2[count] = r2;
                c.owner[count] = j;
                c.delta[count] = entry.delta;
                c.gamma[count] = entry.gamma;
                c.numerator[count] = numerator;
                // Compact in list order. The next candidate overwrites a rejected slot.
                count += static_cast<int>(r2 < rc2);
            }
            c.evaluate(count, onset_, 1. / (cutoff_ - onset_));
            for (int k = 0; k < count; ++k)
            {
                totals.energy += c.energy[k];
                const Vec3 d{c.dx[k], c.dy[k], c.dz[k]};
                const Vec3 force = d * c.factor[k];
                if (ctx.forces_requested)
                {
                    sum = sum + force;
                    auto& other = sites_[c.owner[k]].force;
                    other = other - force;
                }
                if (ctx.stress_requested)
                    totals.virial.add_pair(d.x(), d.y(), d.z(), force.x(), force.y(), force.z());
            }
        }
        sites_[i].force = sites_[i].force + sum;
    }
    // Ren & Ponder, JPCB 107 (2003), 5933. Apply the transpose of the
    // affine site map once per owner, leaving other evaluators' forces intact.
    if (ctx.forces_requested)
    {
        auto fx = f.span(kAtom_fx);
        auto fy = f.span(kAtom_fy);
        auto fz = f.span(kAtom_fz);
        for (int i = 0; i < n; ++i)
        {
            const auto& s = sites_[i];
            const auto add = [&](int p, double w) {
                fx[p] += w * s.force.x();
                fy[p] += w * s.force.y();
                fz[p] += w * s.force.z();
            };
            add(i, 1 - s.shift);
            if (s.parent != i)
                add(s.parent, s.shift);
        }
    }
    totals.flush_to(ctx);
}
} // namespace ATV::cpu
