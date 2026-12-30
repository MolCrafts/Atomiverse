/// @brief Bending on two minimum-image legs.
#pragma once
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/box_simd.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>

namespace ATV::cpu::internal
{
// A chunk owns its scalar and SIMD partial sums. Laws accepting a batch of
// cosines and a lane-wise type array can use the orthorhombic image kernel.
template <bool Force, bool Virial, bool Restricted, class Law, class Endpoint>
class AngleChunk
{
    using Batch = xsimd::batch<double>;
    static constexpr int width = Batch::size;
    // A law that requests the endpoint sine also needs the same bending
    // plane for the projection. Cosine-only laws retain their product order.
    static constexpr bool uses_sine =
        requires(const Law& potential, int type, double cosine, std::optional<double> sine) {
            potential.template operator()<true>(type, cosine, sine);
        };
    static constexpr bool coupled = requires(const Law& potential, int type, double cosine, double r, double s) {
        potential.template operator()<true>(type, cosine, r, s);
    };
    static_assert(!(uses_sine && coupled), "The sine projection handles only angular forces");
    // Reconstructing sin θ from cos θ amplifies rounding by 1/sin²θ.
    // For laws requesting the sine, limit that amplification to 5.1e5.
    // Parallel legs can round a few ulps inside the interval. Check the
    // bending plane there without imposing a floor on the restricted law.
    static constexpr double margin = Restricted ? 8 * std::numeric_limits<double>::epsilon() : 0.;
    static constexpr double interior = uses_sine ? 1. - 1e-6 : 1. - margin;
    const Box& box;
    const int* tup;
    const StorageReal* x_ptr;
    const StorageReal* y_ptr;
    const StorageReal* z_ptr;
    md::ForceRows tf;
    const Law& law;
    const Endpoint& endpoint;
    double pair_energy = 0;
    bool invalid = false;
    double energy_total = 0;
    md::Voigt6 vir_local;
    Batch virial[6] = {Batch(0.), Batch(0.), Batch(0.), Batch(0.), Batch(0.), Batch(0.)};

    // Scatter in tuple order. Even within one batch, successive angles
    // can share any of the three atoms.
    void scatter(std::ptrdiff_t t, double ix, double iy, double iz, double kx, double ky, double kz)
    {
        const int i = tup[4 * t];
        const int j = tup[4 * t + 1];
        const int k = tup[4 * t + 2];
        tf.fx[i] += ix;
        tf.fy[i] += iy;
        tf.fz[i] += iz;
        tf.fx[k] += kx;
        tf.fy[k] += ky;
        tf.fz[k] += kz;
        tf.fx[j] -= ix + kx;
        tf.fy[j] -= iy + ky;
        tf.fz[j] -= iz + kz;
    }

    // Resolve the normal for force projection and, near collinearity,
    // the sine needed by the scalar angle law and the virial.
    template <class T>
    static std::optional<double> bending_plane(const T* d1, const T* d2, T* normal, T ab, T& cosine)
    {
        if constexpr (std::is_same_v<T, double>)
        {
            if (std::abs(cosine) >= interior)
            {
                // Kahan's determinant recovers the rounded product's error.
                // A single fused subtraction can give nonzero u × (-u).
                for (int l = 0; l < 3; ++l)
                {
                    const int m = (l + 1) % 3;
                    const int n = (l + 2) % 3;
                    const double product = d1[n] * d2[m];
                    normal[l] = std::fma(d1[m], d2[n], -product) + std::fma(-d1[n], d2[m], product);
                }
                const double sine = std::hypot(normal[0], normal[1], normal[2]) / ab;
                if (sine == 0.)
                    cosine = std::copysign(1., cosine);
                return sine;
            }
        }
        for (int l = 0; l < 3; ++l)
        {
            const int m = (l + 1) % 3;
            const int n = (l + 2) % 3;
            normal[l] = d1[m] * d2[n] - d1[n] * d2[m];
        }
        return std::nullopt;
    }

    static bool valid_cosine(const double* d1, const double* d2, double ab, double& cosine)
    {
        cosine = std::clamp(cosine, -1., 1.);
        if constexpr (Restricted)
        {
            if (std::abs(cosine) >= interior)
            {
                // Restore the exact endpoint for parallel legs before dividing by sin² θ.
                double normal[3];
                bending_plane(d1, d2, normal, ab, cosine);
            }
            return std::abs(cosine) < 1.;
        }
        return std::isfinite(cosine);
    }

    template <class T>
    void gradient(std::ptrdiff_t t, const T* d1, const T* d2, const T* normal, T cosine, T aa, T bb, T ab,
                  const auto& result, std::optional<double> endpoint_sine)
    {
        constexpr bool vectorized = std::is_same_v<T, Batch>;
        T fi[3];
        T fk[3];
        const T a = std::get<1>(result);
        if constexpr (uses_sine)
        {
            // With w = u × v, u × w = (u·v)u - |u|²v.
            const T factor = a / ab;
            const T left_scale = factor / aa;
            const T right_scale = factor / bb;
            for (int l = 0; l < 3; ++l)
            {
                const int m = (l + 1) % 3;
                const int n = (l + 2) % 3;
                fi[l] = left_scale * (d1[m] * normal[n] - d1[n] * normal[m]);
                fk[l] = right_scale * (d2[n] * normal[m] - d2[m] * normal[n]);
            }
        }
        else
        {
            T a11 = a * cosine / aa;
            T a22 = a * cosine / bb;
            if constexpr (coupled)
            {
                a11 += std::get<2>(result);
                a22 += std::get<3>(result);
            }
            const T a12 = -a / ab;
            for (int l = 0; l < 3; ++l)
            {
                fi[l] = a11 * d1[l] + a12 * d2[l];
                fk[l] = a22 * d2[l] + a12 * d1[l];
            }
        }
        if constexpr (Force && vectorized)
        {
            alignas(Batch) double left[3][width];
            alignas(Batch) double right[3][width];
            for (int l = 0; l < 3; ++l)
            {
                fi[l].store_aligned(left[l]);
                fk[l].store_aligned(right[l]);
            }
            for (int l = 0; l < width; ++l)
                scatter(t + l, left[0][l], left[1][l], left[2][l], right[0][l], right[1][l], right[2][l]);
        }
        else if constexpr (Force)
        {
            scatter(t, fi[0], fi[1], fi[2], fk[0], fk[1], fk[2]);
        }
        if constexpr (Virial && vectorized)
        {
            auto add = [&](int m, int x, int y) { virial[m] += d1[x] * fi[y] + d2[x] * fk[y]; };
            add(0, 0, 0);
            add(1, 1, 1);
            add(2, 2, 2);
            add(3, 0, 1);
            add(4, 0, 2);
            add(5, 1, 2);
        }
        else if constexpr (Virial)
        {
            if (endpoint_sine)
            {
                // Avoid subtracting O(1) terms for a nearly straight fractional bend.
                // u ⊗ fi + v ⊗ fk = fi ⊗ (v × w)/|v|² - (a/ab) sin²θ u ⊗ v.
                const Vec3 v{d2[0], d2[1], d2[2]};
                const auto tangent = v.cross({normal[0], normal[1], normal[2]}) / bb;
                const double sine = *endpoint_sine;
                const double radial = -(a / ab) * sine * sine;
                vir_local.add_pair(fi[0], fi[1], fi[2], tangent.x(), tangent.y(), tangent.z());
                vir_local.add_pair(d1[0], d1[1], d1[2], radial * d2[0], radial * d2[1], radial * d2[2]);
                return;
            }
            vir_local.add_pair(d1[0], d1[1], d1[2], fi[0], fi[1], fi[2]);
            vir_local.add_pair(d2[0], d2[1], d2[2], fk[0], fk[1], fk[2]);
        }
    }

    template <class T>
    [[nodiscard]] auto evaluate(auto type, T cosine, T r, T s, std::optional<double> endpoint_sine) const
    {
        constexpr bool gradient_requested = Force || Virial;
        if constexpr (coupled)
        {
            return law.template operator()<gradient_requested>(type, cosine, r, s);
        }
        else if constexpr (uses_sine && std::is_same_v<T, double>)
        {
            return law.template operator()<gradient_requested>(type, cosine, endpoint_sine);
        }
        else
        {
            return law.template operator()<gradient_requested>(type, cosine);
        }
    }

    template <class T>
    bool bend(std::ptrdiff_t t)
    {
        constexpr bool vectorized = std::is_same_v<T, Batch>;
        T d1[3];
        T d2[3];
        int indices[4][width];
        if constexpr (vectorized)
        {
            for (int lane = 0; lane < width; ++lane)
            {
                for (int column = 0; column < 4; ++column)
                    indices[column][lane] = tup[4 * (t + lane) + column];
            }
            using Id = xsimd::batch<std::int64_t>;
            const auto i = Id::load_unaligned(indices[0]);
            const auto j = Id::load_unaligned(indices[1]);
            const auto k = Id::load_unaligned(indices[2]);
            auto legs = [&](int axis, const StorageReal* p) {
                const auto center = Batch::gather(p, j);
                d1[axis] = Batch::gather(p, i) - center;
                d2[axis] = Batch::gather(p, k) - center;
            };
            legs(0, x_ptr);
            legs(1, y_ptr);
            legs(2, z_ptr);
            box.min_image_batch(d1[0], d1[1], d1[2]);
            box.min_image_batch(d2[0], d2[1], d2[2]);
        }
        else
        {
            const int j = tup[4 * t + 1];
            auto leg = [&](int i, double* d) {
                d[0] = static_cast<double>(x_ptr[i]) - static_cast<double>(x_ptr[j]);
                d[1] = static_cast<double>(y_ptr[i]) - static_cast<double>(y_ptr[j]);
                d[2] = static_cast<double>(z_ptr[i]) - static_cast<double>(z_ptr[j]);
                box.min_image(d[0], d[1], d[2]);
            };
            leg(tup[4 * t], d1);
            leg(tup[4 * t + 2], d2);
        }

        const T aa = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2];
        const T bb = d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2];
        if constexpr (vectorized)
        {
            if (!xsimd::all((aa > T(0.)) & (bb > T(0.))))
                return false;
        }
        else if (!(aa > 0 && bb > 0))
        {
            invalid = true;
            return true;
        }
        using std::sqrt;
        const T r = sqrt(aa);
        const T s = sqrt(bb);
        const T ab = r * s;
        T cosine = (d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) / ab;
        T normal[3]{};
        std::optional<double> endpoint_sine;
        if constexpr (vectorized)
        {
            // Leave invalid and collinear rows to the scalar checks before any tally.
            if (!xsimd::all(xsimd::abs(cosine) < T(interior)))
                return false;
        }
        else
        {
            if (!valid_cosine(d1, d2, ab, cosine))
            {
                invalid = true;
                return true;
            }
        }
        if constexpr (uses_sine)
            endpoint_sine = bending_plane(d1, d2, normal, ab, cosine);
        auto type = [&] {
            if constexpr (vectorized)
            {
                return indices[3];
            }
            else
            {
                return tup[4 * t + 3];
            }
        };
        auto result = evaluate(type(), cosine, r, s, endpoint_sine);
        const auto& energy = std::get<0>(result);
        if constexpr (vectorized)
        {
            alignas(Batch) double values[width];
            energy.store_aligned(values);
            for (double value : values)
                energy_total += value;
        }
        else
        {
            energy_total += energy;
            if constexpr (!std::is_same_v<Endpoint, std::nullptr_t>)
            {
                // The endpoint pair uses these same two images even at a straight bend.
                // Scatter independently so its force never enters the centre sum.
                pair_energy +=
                    endpoint.template operator()<Force, Virial>(t, tup[4 * t], tup[4 * t + 2], d1, d2, tf, vir_local);
            }
            if constexpr (uses_sine)
            {
                if (endpoint_sine == 0.)
                    return true;
            }
            else if constexpr (Force || Virial)
            {
                // A nonzero bend can round to ±1. Parallel legs still transmit radial forces.
                if (std::abs(cosine) == 1.0)
                {
                    const Vec3 u{d1[0], d1[1], d1[2]};
                    const Vec3 v{d2[0], d2[1], d2[2]};
                    const auto cross = u.cross(v);
                    if (cross.x() == 0 && cross.y() == 0 && cross.z() == 0)
                    {
                        if constexpr (!coupled)
                            return true;
                        std::get<1>(result) = 0.;
                    }
                }
            }
        }
        if constexpr (Force || Virial)
            gradient(t, d1, d2, normal, cosine, aa, bb, ab, result, endpoint_sine);
        return true;
    }

  public:
    AngleChunk(const Box& cell, const int* tuples, const StorageReal* x, const StorageReal* y, const StorageReal* z,
               md::ForceRows rows, const Law& potential, const Endpoint& pair)
        : box(cell), tup(tuples), x_ptr(x), y_ptr(y), z_ptr(z), tf(rows), law(potential), endpoint(pair)
    {
    }

    bool accumulate(int t_begin, int t_end, md::ForcePass& forces, int c)
    {
        constexpr bool batched = requires(const int* types_in_batch, Batch cosine) {
            law.template operator()<true>(types_in_batch, cosine);
        } || requires(const int* types_in_batch, Batch cosine, Batch r, Batch s) {
            law.template operator()<true>(types_in_batch, cosine, r, s);
        };
        int t = t_begin;
        if constexpr (batched && std::is_same_v<Endpoint, std::nullptr_t>)
        {
            if (box.is_orthorhombic())
            {
                for (; t_end - t >= width; t += width)
                {
                    if (!bend<Batch>(t))
                    {
                        for (int lane = 0; lane < width; ++lane)
                            bend<double>(t + lane);
                    }
                }
            }
            // Only the virial changes summation order (1e-8 relative against
            // reference stresses). Partial sums still combine in chunk order.
            if constexpr (Virial)
            {
                for (int m = 0; m < 6; ++m)
                    vir_local.v[m] += xsimd::reduce_add(virial[m]);
            }
        }
        for (; t < t_end; ++t)
            bend<double>(t);
        forces.store(c, energy_total, vir_local, pair_energy);
        return !invalid;
    }
};

// Law<need_gradient>(type, cosine) returns energy and the force
// multiplier q/sin(theta), where q is the signed angular force.
// A law taking both leg lengths also returns -dE/dr / r and -dE/ds / s.
// Scalar laws may also take the cross-product sine near either endpoint.
// An optional scalar endpoint law returns pair energy and accumulates
// its own forces and virial in the same chunk as the bend.
template <bool Restricted = false, class Law, class Endpoint = std::nullptr_t>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one parallel loop over the angles, with one law per call
void angle_loop(const LaunchContext& ctx, md::BondedTupleCache& cache, std::size_t types, const char* style, Law law,
                Endpoint endpoint = nullptr)
{
    auto& f = ctx.frame;
    if (cache.stale(ctx))
    {
        const auto num_angle = f.span(kAtom_num_angle);
        const auto angle_atom = f.span(kAtom_angle_atom);
        const auto angle_type = f.span(kAtom_angle_type);

        const md::ResolveView rv(ctx);
        const int nlocal = rv.n_local();
        const auto slots = f.meta.get(kAnglePerAtom);

        // Layout {i, j, k, type} per angle, j = centre/owner (order i1, i2,
        // i3).
        cache.flat.clear();
        cache.dropped_at_build = 0;
        for (int j = 0; j < nlocal; ++j)
        {
            const int na = num_angle[j];
            if (na < 0 || na > slots)
                throw std::runtime_error(std::string(style) + ": invalid angle count on Frame");
            for (int m = 0; m < na; ++m)
            {
                const int type = angle_type(j, m);
                if (type < 0 || static_cast<std::size_t>(type) >= types)
                {
                    throw std::runtime_error(std::string(style) + ": angle type " + std::to_string(type) +
                                             " outside coefficient tables, supply one entry per "
                                             "zero-based type");
                }
                const int i = rv.resolve(angle_atom(j, 2 * m + 0));
                const int k = rv.resolve(angle_atom(j, 2 * m + 1));
                if (i < 0 || k < 0)
                {
                    ++cache.dropped_at_build;
                    continue;
                }
                if (cache.flat.size() + 4 > cache.flat.capacity())
                {
                    throw std::runtime_error(std::string(style) + ": topology outgrew reserved storage, "
                                                                  "start a new run after expanding the Frame");
                }
                cache.flat.insert(cache.flat.end(), {i, j, k, type});
            }
        }
        cache.mark_built(ctx);
    }
    cache.require_complete(ctx, style);
    const int n_tuples = static_cast<int>(cache.flat.size()) / 4;
    if (n_tuples == 0)
        return;
    const int* __restrict tup = cache.flat.data();
    const StorageReal* __restrict x_ptr = f.span(kAtom_x);
    const StorageReal* __restrict y_ptr = f.span(kAtom_y);
    const StorageReal* __restrict z_ptr = f.span(kAtom_z);

    md::ForcePass forces(ctx);
    const bool do_force = ctx.forces_requested;
    const bool do_virial = ctx.stress_requested;
    std::atomic<bool> invalid{false};
    auto evaluate = [&]<bool Force, bool Virial> {
        forces.for_each_chunk(n_tuples, [&](int c, int t_begin, int t_end, md::ForceRows tf) {
            AngleChunk<Force, Virial, Restricted, Law, Endpoint> chunk(f.box, tup, x_ptr, y_ptr, z_ptr, tf, law,
                                                                       endpoint);
            if (!chunk.accumulate(t_begin, t_end, forces, c))
                invalid.store(true, std::memory_order_relaxed);
        });
    };
    if (do_force && do_virial)
    {
        evaluate.template operator()<true, true>();
    }
    else if (do_force)
    {
        evaluate.template operator()<true, false>();
    }
    else if (do_virial)
    {
        evaluate.template operator()<false, true>();
    }
    else
    {
        evaluate.template operator()<false, false>();
    }
    if (invalid.load(std::memory_order_relaxed))
    {
        if constexpr (Restricted)
            throw std::runtime_error(std::string(style) + ": singular bend, require nonzero legs and |cos(theta)| < 1");
        throw std::runtime_error(std::string(style) + ": zero-length or invalid minimum-image angle leg");
    }
    const double energy_total = forces.energy();

    f.meta.get(kEnergy) += energy_total;
    f.meta.get(kEnergyAngle) += energy_total;
    if constexpr (!std::is_same_v<Endpoint, std::nullptr_t>)
    {
        const double pair_energy = forces.extra();
        f.meta.get(kEnergy) += pair_energy;
        f.meta.get(kEnergyPair) += pair_energy;
    }
    if (do_virial)
        forces.virial().flush_to(f.meta.get(kStress));
}
} // namespace ATV::cpu::internal
