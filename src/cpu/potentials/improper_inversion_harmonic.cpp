#include "atomiverse/cpu/potentials/improper_inversion_harmonic.h"

#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/box_simd.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace ATV::cpu
{
namespace
{
// Only integer hints survive a rebind. No Frame pointer or revision survives with them.
void forget_frame(md::BondedTupleCache& cache)
{
    md::BondedTupleCache fresh;
    fresh.flat.swap(cache.flat);
    cache = std::move(fresh);
}

// Topology belongs to J even though I is the physical centre.
std::string_view resolve_impropers(const LaunchContext& ctx, md::BondedTupleCache& cache, std::size_t types,
                                   std::span<int> tag_rows)
{
    const md::ResolveView view(ctx);
    const auto& frame = std::as_const(ctx.frame);
    const auto* count = frame.span(kAtom_num_improper).data();
    const auto partner = frame.span(kAtom_improper_atom);
    const auto kind = frame.span(kAtom_improper_type);
    const auto slots = std::min<std::int64_t>({frame.meta.get(kImproperPerAtom), kind.cols(), partner.cols() / 3});

    const auto* tags = frame.span(kAtom_tag).data();
    const int n = view.n_local();
    const auto& runtime = ctx.runtime.md;
    const bool self_images = runtime.image_owner != nullptr && runtime.image_owner_rows == view.n_force();
    const bool local = !tag_rows.empty() && !multi_rank_dd(ctx.runtime) && (n == view.n_force() || self_images) &&
                       frame.meta.get(kTagIndex).size() == static_cast<std::size_t>(n);

    // Repeated evaluations and halo rebuilds can leave all owned partners in place.
    // Verify the complete ordered topology in one pass before rebuilding the tag buckets.
    const auto same_tuples = [&] {
        std::span<const int> remaining(cache.flat);
        for (int j = 0; j < n; ++j)
        {
            if (count[j] < 0 || count[j] > slots)
                return false;
            for (int m = 0; m < count[j]; ++m)
            {
                if (remaining.size() < 5 || remaining[1] != j || remaining[4] != kind(j, m))
                    return false;
                const auto* triple = &partner(j, 3 * m);
                if (remaining[0] >= n || remaining[2] >= n || remaining[3] >= n || tags[remaining[0]] != triple[0] ||
                    tags[remaining[2]] != triple[1] || tags[remaining[3]] != triple[2])
                    return false;
                remaining = remaining.subspan(5);
            }
        }
        return remaining.empty();
    };
    if (local && !cache.flat.empty() && cache.dropped_at_build == 0 && same_tuples())
        return {};

    // Keep the reserved storage, but a failed rebuild must leave no valid Frame identity.
    forget_frame(cache);
    cache.flat.clear();
    // A spatial sort permutes even consecutive tags. Bucket the owned rows in one pass
    // and verify each hit against the live tags. Collisions, incomplete indices and remote ghosts
    // still use the authoritative map. A stale bucket cannot match an absent tag.
    const auto bucket = [mask = tag_rows.size() - 1](TagInt tag) { return static_cast<std::size_t>(tag) & mask; };
    if (local)
    {
        for (int row = 0; row < n; ++row)
            tag_rows[bucket(tags[row])] = row;
    }
    const auto resolve = [&](TagInt tag) {
        if (local)
        {
            const int row = tag_rows[bucket(tag)];
            if (row < n && tags[row] == tag)
                return row;
        }
        return view.resolve(tag);
    };
    for (int j = 0; j < n; ++j)
    {
        if (count[j] < 0 || count[j] > slots)
            return "invalid improper count, check the Frame topology";
        for (int m = 0; m < count[j]; ++m)
        {
            const int type = kind(j, m);
            if (type < 0 || static_cast<std::size_t>(type) >= types)
                return "supply coefficients for every zero-based improper type";
            const auto* triple = &partner(j, 3 * m);
            const int i = resolve(triple[0]);
            const int k = resolve(triple[1]);
            const int l = resolve(triple[2]);
            if (i < 0 || k < 0 || l < 0)
            {
                ++cache.dropped_at_build;
                continue;
            }
            if (cache.flat.size() + 5 > cache.flat.capacity())
                return "restart the run after expanding the Frame topology";
            cache.flat.insert(cache.flat.end(), {i, j, k, l, type});
        }
    }
    return {};
}

using Batch = xsimd::batch<double>;
template <class T>
using Leg = std::array<T, 3>;
template <class T>
using Legs = std::array<Leg<T>, 3>;

// Wilson–Decius elevations share T = r0 · (r1 × r2). For cyclic i,j,k,
// n_i = r_j × r_k, A_i = |r_i|², B_i = |n_i|², P_i = |r_i × n_i|.
// P_i² + T² = A_i B_i, so atan2(|T|,P_i) avoids cancellation at either pole.
// P_i dω_i = sign(T) dT − |T|/2 (dA_i/A_i + dB_i/B_i).
// Accumulate the common dT only once and differentiate B_i = A_j A_k − (r_j · r_k)².
// This takes constant work and storage per tuple, with one scatter per atom.
template <bool Gradient, class T>
bool inversion(const Legs<T>& r, T k, T target, T& energy, Legs<T>& force)
{
    const auto dot = [](const Leg<T>& u, const Leg<T>& v) { return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]; };
    const auto cross = [](const Leg<T>& u, const Leg<T>& v) -> Leg<T> {
        return {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
    };
    const Legs<T> n{cross(r[1], r[2]), cross(r[2], r[0]), cross(r[0], r[1])};
    const T triple = dot(r[0], n[0]);
    const T s = xsimd::abs(triple);
    if (!xsimd::all(xsimd::isfinite(s)))
        return false;
    Leg<T> q;
    Leg<T> a;
    Leg<T> b;
    T squared(0.);
    for (int i = 0; i < 3; ++i)
    {
        a[i] = dot(r[i], r[i]);
        b[i] = dot(n[i], n[i]);
        const auto projection = cross(r[i], n[i]);
        const T p = xsimd::sqrt(dot(projection, projection));
        if (!xsimd::all(a[i] > T(0.)) || !xsimd::all(b[i] > T(0.)) || !xsimd::all(xsimd::isfinite(p)) ||
            (Gradient && xsimd::any(p == T(0.))))
            return false;
        // A zero triple product gives zero elevation exactly. Recovering it from
        // a rounded cosine would perturb the planar energy linearly in the angle.
        const T angle = xsimd::atan2(s, p);
        const T delta = angle - target;
        squared += delta * delta;
        if constexpr (Gradient)
            q[i] = xsimd::select(angle <= T(1e-12), T(0.), T(2.) * k * delta / p);
    }
    energy = k * squared;
    if constexpr (Gradient)
    {
        const T common = xsimd::copysign(T(1.), triple) * (q[0] + q[1] + q[2]);
        for (int i = 0; i < 3; ++i)
        {
            const T scale = s * q[i] / a[i];
            for (int d = 0; d < 3; ++d)
                force[i][d] = r[i][d] * scale - n[i][d] * common;
        }
        for (int i = 0; i < 3; ++i)
        {
            const int j = (i + 1) % 3;
            const int l = (i + 2) % 3;
            const T product = dot(r[j], r[l]);
            const T scale = s * q[i] / b[i];
            for (int d = 0; d < 3; ++d)
            {
                force[j][d] += (r[j][d] * a[l] - r[l][d] * product) * scale;
                force[l][d] += (r[l][d] * a[j] - r[j][d] * product) * scale;
            }
        }
    }
    return true;
}

// A lane owns one tuple. Store and scatter in topology order because atoms
// can occur in several lanes, even in different roles. No horizontal sums.
template <bool Force, bool Stress, class T>
void scatter(const int* tuples, const Legs<T>& r, const Legs<T>& force, T value, md::ForceRows rows, double& energy,
             md::Voigt6& virial)
{
    constexpr int width = std::is_same_v<T, Batch> ? Batch::size : 1;
    using Lanes = std::array<double, width>;
    auto store = [](T v, Lanes& out) {
        if constexpr (std::is_same_v<T, Batch>)
        {
            v.store_unaligned(out.data());
        }
        else
        {
            out[0] = v;
        }
    };
    Lanes energies;
    Legs<Lanes> f;
    Legs<Lanes> legs;
    store(value, energies);
    if constexpr (Force || Stress)
    {
        for (int i = 0; i < 3; ++i)
        {
            for (int d = 0; d < 3; ++d)
            {
                store(force[i][d], f[i][d]);
                if constexpr (Stress)
                    store(r[i][d], legs[i][d]);
            }
        }
    }
    for (int lane = 0; lane < width; ++lane)
    {
        energy += energies[lane];
        const auto* tuple = tuples + 5ULL * lane;
        for (int i = 0; i < 3; ++i)
        {
            if constexpr (Force)
            {
                const int atom = tuple[i + 1];
                rows.fx[atom] += f[i][0][lane];
                rows.fy[atom] += f[i][1][lane];
                rows.fz[atom] += f[i][2][lane];
            }
            if constexpr (Stress)
            {
                virial.add_pair(legs[i][0][lane], legs[i][1][lane], legs[i][2][lane], f[i][0][lane], f[i][1][lane],
                                f[i][2][lane]);
            }
        }
        if constexpr (Force)
        {
            const int centre = tuple[0];
            rows.fx[centre] -= f[0][0][lane] + f[1][0][lane] + f[2][0][lane];
            rows.fy[centre] -= f[0][1][lane] + f[1][1][lane] + f[2][1][lane];
            rows.fz[centre] -= f[0][2][lane] + f[1][2][lane] + f[2][2][lane];
        }
    }
}
} // namespace

ImproperInversionHarmonic::ImproperInversionHarmonic(std::vector<double> K, std::vector<double> omega0)
    : k_(std::move(K)), omega0_(std::move(omega0))
{
    if (k_.empty() || k_.size() != omega0_.size())
        throw std::invalid_argument("ImproperInversionHarmonic: supply nonempty K and omega0 tables of equal length");
    for (std::size_t i = 0; i < k_.size(); ++i)
    {
        if (!std::isfinite(k_[i]) || !std::isfinite(omega0_[i]))
            throw std::invalid_argument("ImproperInversionHarmonic: supply finite coefficients");
    }
}

void ImproperInversionHarmonic::build(const BuildContext& ctx)
{
    cache_.flat.reserve(5ULL * ctx.frame.capacity() * ctx.frame.meta.get(kImproperPerAtom));
    if (!multi_rank_dd(ctx.runtime) && ctx.frame.meta.get(kImproperPerAtom) > 0)
        tag_rows_.resize(std::bit_ceil(static_cast<std::size_t>(ctx.frame.nlocal())));
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void ImproperInversionHarmonic::destroy(const DestroyContext& /*ctx*/)
{
    if (tag_rows_.empty() || cache_.flat.empty() || cache_.dropped_at_build != 0)
    {
        cache_.clear();
    }
    else
    {
        forget_frame(cache_);
    }
    tag_rows_.clear();
    tag_rows_.shrink_to_fit();
}

void ImproperInversionHarmonic::compute(const LaunchContext& ctx)
{
    const bool stale = cache_.stale(ctx);
    const auto error = stale ? resolve_impropers(ctx, cache_, k_.size(), tag_rows_) : std::string_view{};
    cache_.require_complete(ctx, "ImproperInversionHarmonic", error);
    if (stale)
        cache_.mark_built(ctx);
    if (cache_.flat.empty() && !multi_rank_dd(ctx.runtime))
        return;

    auto& frame = ctx.frame;
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    md::ForcePass pass(ctx);
    auto evaluate = [&]<bool Force, bool Stress> {
        constexpr bool gradient = Force || Stress;
        pass.for_each_chunk(
            static_cast<int>(cache_.flat.size() / 5), [&](int chunk, int begin, int end, md::ForceRows rows) {
                double energy = 0;
                md::Voigt6 virial;
                int t = begin;
                const int batch_end = frame.box.is_orthorhombic() ? end : begin;
                constexpr int width = Batch::size;
                using Index = xsimd::batch<std::int64_t>;
                for (; batch_end - t >= width; t += width)
                {
                    const auto* tuples = cache_.flat.data() + 5ULL * t;
                    int index[5][width];
                    for (int lane = 0; lane < width; ++lane)
                    {
                        for (int col = 0; col < 5; ++col)
                            index[col][lane] = tuples[5 * lane + col];
                    }
                    const auto centre = Index::load_unaligned(index[0]);
                    const auto type = Index::load_unaligned(index[4]);
                    Legs<Batch> r;
                    Legs<Batch> force;
                    const Batch origin[]{Batch::gather(x.data(), centre), Batch::gather(y.data(), centre),
                                         Batch::gather(z.data(), centre)};
                    for (int i = 0; i < 3; ++i)
                    {
                        const auto atom = Index::load_unaligned(index[i + 1]);
                        r[i] = {Batch::gather(x.data(), atom) - origin[0], Batch::gather(y.data(), atom) - origin[1],
                                Batch::gather(z.data(), atom) - origin[2]};
                        frame.box.min_image_batch(r[i][0], r[i][1], r[i][2]);
                    }
                    Batch value;
                    if (!inversion<gradient>(r, Batch::gather(k_.data(), type) / 3.,
                                             Batch::gather(omega0_.data(), type), value, force))
                    {
                        pass.store(chunk, energy, virial, 1);
                        return;
                    }
                    scatter<Force, Stress>(tuples, r, force, value, rows, energy, virial);
                }
                for (; t < end; ++t)
                {
                    const auto* tuple = cache_.flat.data() + 5ULL * t;
                    const int centre = tuple[0];
                    const int type = tuple[4];
                    Legs<double> r;
                    Legs<double> force;
                    for (int i = 0; i < 3; ++i)
                    {
                        const int atom = tuple[i + 1];
                        r[i] = {static_cast<double>(x[atom]) - x[centre], static_cast<double>(y[atom]) - y[centre],
                                static_cast<double>(z[atom]) - z[centre]};
                        frame.box.min_image(r[i][0], r[i][1], r[i][2]);
                    }
                    double value = 0;
                    if (!inversion<gradient>(r, k_[type] / 3., omega0_[type], value, force))
                    {
                        pass.store(chunk, energy, virial, 1);
                        return;
                    }
                    scatter<Force, Stress>(tuple, r, force, value, rows, energy, virial);
                }
                pass.store(chunk, energy, virial);
            });
    };
    if (ctx.forces_requested && ctx.stress_requested)
    {
        evaluate.template operator()<true, true>();
    }
    else if (ctx.forces_requested)
    {
        evaluate.template operator()<true, false>();
    }
    else if (ctx.stress_requested)
    {
        evaluate.template operator()<false, true>();
    }
    else
    {
        evaluate.template operator()<false, false>();
    }
    // Empty owners must also report before the driver's energy reduction.
    int invalid = static_cast<int>(pass.extra() != 0);
#ifdef ATV_HAS_MPI
    if (multi_rank_dd(ctx.runtime))
        MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, ctx.runtime.md.dd->cart_comm);
#endif
    if (invalid)
    {
        throw std::runtime_error(
            "ImproperInversionHarmonic: check for invalid legs, collinear pairs or a perpendicular leg");
    }
    const double energy = pass.energy();
    frame.meta.get(kEnergy) += energy;
    frame.meta.get(kEnergyImproper) += energy;
    if (ctx.stress_requested)
        pass.virial().flush_to(frame.meta.get(kStress));
}
} // namespace ATV::cpu
