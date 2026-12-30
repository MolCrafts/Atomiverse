#include "atomiverse/cpu/potentials/improper_umbrella.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "internal/local_partner.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{

ImproperUmbrella::ImproperUmbrella(std::vector<double> K, std::vector<double> w0) : K_(std::move(K)), w0_(std::move(w0))
{
    if (K_.empty() || K_.size() != w0_.size())
        throw std::invalid_argument("ImproperUmbrella requires matching nonempty K and w0");
    coeff_.reserve(K_.size());
    for (std::size_t i = 0; i < K_.size(); ++i)
    {
        const double w = w0_[i];
        if (!std::isfinite(K_[i]) || !std::isfinite(w))
            throw std::invalid_argument("ImproperUmbrella requires finite K and w0");
        double scale = K_[i];
        if (w != 0)
        {
            const double sine = std::sin(w);
            if (std::remainder(w, std::numbers::pi) == 0 || sine * sine == 0)
                throw std::invalid_argument("ImproperUmbrella: singular w0");
            scale /= sine * sine;
            if (!std::isfinite(scale))
                throw std::invalid_argument("ImproperUmbrella: coefficient overflow");
        }
        coeff_.push_back({scale, std::cos(w), w == 0});
    }
}

void ImproperUmbrella::build(const BuildContext& ctx)
{
    cache_.flat.reserve(std::size_t{5} * ctx.frame.capacity() * ctx.frame.meta.get(kImproperPerAtom));
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

std::string_view ImproperUmbrella::resolve(const LaunchContext& ctx)
{
    // Invalidate the old identity even on failure, keeping the reserved storage.
    md::BondedTupleCache fresh;
    fresh.flat.swap(cache_.flat);
    cache_ = std::move(fresh);
    cache_.flat.clear();
    const auto& f = ctx.frame;
    const auto count = f.span(kAtom_num_improper);
    const auto partners = f.span(kAtom_improper_atom);
    const auto types = f.span(kAtom_improper_type);
    const md::ResolveView view(ctx);
    const auto partner = internal::local_partner(ctx, view);
    const auto slots = f.meta.get(kImproperPerAtom);
    const auto limit = std::min<std::size_t>(cache_.flat.capacity() / 5, std::numeric_limits<int>::max());
    for (int j = 0; j < view.n_local(); ++j)
    {
        if (count[j] < 0 || count[j] > slots || count[j] > types.cols() || count[j] > partners.cols() / 3)
            return "invalid improper count, reserve topology on the Frame";
        if (cache_.flat.size() / 5 + count[j] > limit)
            return "improper topology exceeds reserved storage, start a new run after expanding the Frame";
        for (int m = 0; m < count[j]; ++m)
        {
            const int type = types(j, m);
            if (type < 0 || static_cast<std::size_t>(type) >= coeff_.size())
                return "supply K and w0 for every zero-based improper type";
            const int i = partner(partners(j, 3 * m));
            const int k = partner(partners(j, 3 * m + 1));
            const int l = partner(partners(j, 3 * m + 2));
            if (i < 0 || k < 0 || l < 0)
            {
                ++cache_.dropped_at_build;
                continue;
            }
            cache_.flat.insert(cache_.flat.end(), {i, j, k, l, type});
        }
    }
    return {};
}

void ImproperUmbrella::compute(const LaunchContext& ctx)
{
    const bool rebuild = cache_.stale(ctx);
    const auto error = rebuild ? resolve(ctx) : std::string_view{};
    cache_.require_complete(ctx, "ImproperUmbrella", error);
    if (rebuild)
        cache_.mark_built(ctx);
    auto& f = ctx.frame;
    const double interior = 0.49 * std::min({f.box.face_height(0), f.box.face_height(1), f.box.face_height(2)});
    const int n_tuples = static_cast<int>(cache_.flat.size() / 5);
    if (n_tuples == 0)
        return;
    const int* __restrict tup = cache_.flat.data();

    const StorageReal* __restrict x_ptr = f.span(kAtom_x);
    const StorageReal* __restrict y_ptr = f.span(kAtom_y);
    const StorageReal* __restrict z_ptr = f.span(kAtom_z);

    std::atomic<bool> invalid{false};
    md::ForcePass forces(ctx);

    // Each chunk keeps its own energy and virial and stores them once;
    // ForcePass sums the chunks in order (deterministic per thread count).
    forces.for_each_chunk(n_tuples, [&](int c, int t_begin, int t_end, md::ForceRows tf) {
        double energy_total = 0;
        md::Voigt6 vir_local;

        for (std::ptrdiff_t t = t_begin; t < t_end; ++t)
        {
            const int i1 = tup[5 * t + 0];
            const int i2 = tup[5 * t + 1];
            const int i3 = tup[5 * t + 2];
            const int i4 = tup[5 * t + 3];
            const int type = tup[5 * t + 4];

            // J owns the periodic images. I is the inversion centre.
            auto arm = [&](int j) {
                Vec3 r{static_cast<double>(x_ptr[j]) - x_ptr[i2], static_cast<double>(y_ptr[j]) - y_ptr[i2],
                       static_cast<double>(z_ptr[j]) - z_ptr[i2]};
                if (!(r.norm_squared() < interior * interior))
                    f.box.min_image(r.x(), r.y(), r.z());
                return r;
            };
            const Vec3 ji = arm(i1);
            const Vec3 jk = arm(i3);
            const Vec3 jl = arm(i4);
            const Vec3 u = ji * (-1);
            const Vec3 v = jk - ji;
            const Vec3 h = jl - ji;
            const double ij = u.norm();
            const double ik = v.norm();
            const Vec3 area = u.cross(v);
            constexpr double floor = 0.001;
            const double ir = 1 / std::max(area.norm(), floor);
            const double ih = 1 / std::max(h.norm(), floor);
            const Vec3 n = area * ir;
            const Vec3 q = h * ih;
            const double raw = n.dot(q);
            if (!(std::abs(raw) <= 1.05 && ij > 0 && ik > 0))
            {
                invalid = true;
                continue;
            }
            const double cosine = std::clamp(raw, -1., 1.);
            double s = std::max(std::sqrt(1 - cosine * cosine), floor);
            // Keep the normalized sum even near cancellation.
            if (h.dot(u) / ij + h.dot(v) / ik > 0)
                s = -s;
            const auto& a = coeff_[type];
            const double d = s - a.cosine;
            const double derivative = a.planar ? -a.scale : a.scale * d;
            energy_total += a.planar ? a.scale * (1 - s) : 0.5 * derivative * d;
            if (!ctx.forces_requested && !ctx.stress_requested)
                continue;
            // ds/dc = -c/s. Differentiate the normalized normal and arm.
            const double b = derivative * cosine / s;
            const Vec3 p = q - n * cosine;
            const Vec3 fj = v.cross(p) * (ir * b);
            const Vec3 fk = p.cross(u) * (ir * b);
            const Vec3 fl = (n - q * cosine) * (ih * b);
            const Vec3 fi = (fj + fk + fl) * (-1);
            if (ctx.forces_requested)
            {
                auto scatter = [&](int j, const Vec3& force) {
                    tf.fx[j] += force.x();
                    tf.fy[j] += force.y();
                    tf.fz[j] += force.z();
                };
                scatter(i1, fi);
                scatter(i2, fj);
                scatter(i3, fk);
                scatter(i4, fl);
            }
            if (ctx.stress_requested)
            {
                auto tally = [&](const Vec3& r, const Vec3& force) {
                    vir_local.add_pair(r.x(), r.y(), r.z(), force.x(), force.y(), force.z());
                };
                tally(ji, fi);
                tally(jk, fk);
                tally(jl, fl);
            }
        }
        forces.store(c, energy_total, vir_local);
    });
    if (invalid)
        throw std::runtime_error("ImproperUmbrella: invalid plane projection, check IJ and IK are nonzero");
    const double energy_total = forces.energy();

    f.meta.get(kEnergy) += energy_total;
    f.meta.get(kEnergyImproper) += energy_total;
    if (ctx.stress_requested)
        forces.virial().flush_to(f.meta.get(kStress));
}

void ImproperUmbrella::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
