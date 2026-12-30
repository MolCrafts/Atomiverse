#include "atomiverse/cpu/potentials/improper_distance.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
ImproperDistance::ImproperDistance(std::vector<double> K2, std::vector<double> K4)
    : K2_(std::move(K2)), K4_(std::move(K4))
{
    if (K2_.empty() || K2_.size() != K4_.size())
        throw std::invalid_argument("ImproperDistance: supply nonempty K2 and K4 tables of equal length");
    for (std::size_t t = 0; t < K2_.size(); ++t)
    {
        if (!std::isfinite(K2_[t]) || !std::isfinite(K4_[t]))
            throw std::invalid_argument("ImproperDistance: supply finite K2 and K4 at type " + std::to_string(t));
    }
}

void ImproperDistance::build(const BuildContext& ctx)
{
    cache_.flat.reserve(5ULL * ctx.frame.capacity() * ctx.frame.meta.get(kImproperPerAtom));
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void ImproperDistance::resolve(const LaunchContext& ctx)
{
    if (!cache_.stale(ctx))
    {
        cache_.require_complete(ctx, "ImproperDistance");
        return;
    }

    // Invalidate the old Frame identity before overwriting any tuple. Keep
    // the allocation even if this rebuild fails and the caller retries.
    md::BondedTupleCache fresh;
    fresh.flat.swap(cache_.flat);
    cache_ = std::move(fresh);
    cache_.flat.clear();
    const auto& frame = ctx.frame;
    const auto counts = frame.span(kAtom_num_improper);
    const auto tags = frame.span(kAtom_improper_atom);
    const auto types = frame.span(kAtom_improper_type);
    const auto slots = frame.meta.get(kImproperPerAtom);
    const md::ResolveView view(ctx);
    std::string_view invalid;
    for (int b = 0; b < view.n_local(); ++b)
    {
        if (counts[b] < 0 || counts[b] > slots)
        {
            invalid = "invalid improper count on Frame";
            break;
        }
        for (int j = 0; j < counts[b]; ++j)
        {
            const int type = types(b, j);
            if (type < 0 || static_cast<std::size_t>(type) >= K2_.size())
            {
                invalid = "supply coefficients for every improper type";
                break;
            }
            const int a = view.resolve(tags(b, 3 * j));
            const int c = view.resolve(tags(b, 3 * j + 1));
            const int d = view.resolve(tags(b, 3 * j + 2));
            if (a < 0 || c < 0 || d < 0)
            {
                ++cache_.dropped_at_build;
                continue;
            }
            if (cache_.flat.size() + 5 > cache_.flat.capacity())
            {
                invalid = "restart the run after growing the improper topology";
                break;
            }
            cache_.flat.insert(cache_.flat.end(), {a, b, c, d, type});
        }
    }
    cache_.require_complete(ctx, "ImproperDistance", invalid);
    cache_.mark_built(ctx);
}

void ImproperDistance::compute(const LaunchContext& ctx)
{
    resolve(ctx);
    auto& f = ctx.frame;
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);
    const auto displacement = [&](int i, int j) {
        return Vec3{static_cast<double>(x[i]) - x[j], static_cast<double>(y[i]) - y[j],
                    static_cast<double>(z[i]) - z[j]};
    };
    const auto image = [&](Vec3& r) { f.box.min_image(r.x(), r.y(), r.z()); };
    const double interior = 0.49 * std::min({f.box.face_height(0), f.box.face_height(1), f.box.face_height(2)});

    md::ForcePass pass(ctx);
    const int count = static_cast<int>(cache_.flat.size() / 5);
    pass.for_each_chunk(count, [&](int chunk, int begin, int end, md::ForceRows rows) {
        md::Voigt6 virial;
        double energy = 0;
        const auto scatter = [&](int i, const Vec3& force) {
            rows.fx[i] += force.x();
            rows.fy[i] += force.y();
            rows.fz[i] += force.z();
        };
        const auto tally = [&](const Vec3& dr, const Vec3& force) {
            virial.add_pair(dr.x(), dr.y(), dr.z(), force.x(), force.y(), force.z());
        };
        for (int t = begin; t < end; ++t)
        {
            const int* tuple = cache_.flat.data() + 5ULL * t;
            const int a = tuple[0];
            const int b = tuple[1];
            const int c = tuple[2];
            const int d = tuple[3];
            const int type = tuple[4];
            Vec3 p = displacement(b, a);
            Vec3 u = displacement(c, b);
            Vec3 v = displacement(d, b);
            // Every lattice translation spans at least one face height. Bound all five legs at once:
            // |p+u|² and |p+v|² are at most twice the sum below, so even the virial legs are interior.
            const bool interior_tuple =
                p.norm_squared() + u.norm_squared() + v.norm_squared() < 0.5 * interior * interior;
            if (!interior_tuple)
            {
                image(p);
                image(u);
                image(v);
            }
            const Vec3 m = u.cross(v);
            const double h = m.norm_squared();
            const double g = p.dot(m);
            if (!(h > 0) || !std::isfinite(h) || !std::isfinite(g))
            {
                pass.store(chunk, energy, virial, 1);
                return;
            }
            // Squared height g²/h needs only one division. Its variation
            // 2q [m·δp + (p−qm)·δm] includes motion of the plane normal.
            const double q = g / h;
            const double height2 = g * q;
            const double quartic = K4_[type] * height2;
            energy += height2 * (K2_[type] + quartic);
            if (!ctx.forces_requested && !ctx.stress_requested)
                continue;
            const double scale = 2 * q * (K2_[type] + 2 * quartic);
            const Vec3 tangent = (p - m * q) * scale;
            const Vec3 fa = m * scale;
            const Vec3 fc = tangent.cross(v);
            const Vec3 fd = u.cross(tangent);
            const Vec3 fb = (fa + fc + fd) * -1;
            if (ctx.forces_requested)
            {
                scatter(a, fa);
                scatter(b, fb);
                scatter(c, fc);
                scatter(d, fd);
            }
            if (ctx.stress_requested)
            {
                tally(p, fb);
                Vec3 ca = displacement(c, a);
                Vec3 da = displacement(d, a);
                if (!interior_tuple)
                {
                    image(ca);
                    image(da);
                }
                tally(ca, fc);
                tally(da, fd);
            }
        }
        pass.store(chunk, energy, virial);
    });
    int invalid = static_cast<int>(pass.extra() != 0 || !std::isfinite(pass.energy()));
#ifdef ATV_HAS_MPI
    // Ranks without local tuples must also reject a plane that failed elsewhere.
    if (multi_rank_dd(ctx.runtime))
        MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, ctx.runtime.md.dd->cart_comm);
#endif
    if (invalid != 0)
        throw std::runtime_error("ImproperDistance: supply finite coordinates and a noncollinear B,C,D plane");
    f.meta.get(kEnergy) += pass.energy();
    f.meta.get(kEnergyImproper) += pass.energy();
    if (ctx.stress_requested)
        pass.virial().flush_to(f.meta.get(kStress));
}

void ImproperDistance::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
