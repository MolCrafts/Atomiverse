#include "atomiverse/cpu/potentials/improper_cosine_squared.h"

#include "atomiverse/cpu/frame/box_simd.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "internal/resolve_impropers.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ATV::cpu
{
ImproperCosineSquared::ImproperCosineSquared(std::vector<double> K, std::vector<double> chi0)
    : k_(std::move(K)), chi0_(std::move(chi0))
{
    if (k_.empty() || k_.size() != chi0_.size())
        throw std::invalid_argument("ImproperCosineSquared: supply nonempty K and chi0 tables of equal length");
    phases_.reserve(k_.size());
    for (std::size_t t = 0; t < k_.size(); ++t)
    {
        if (!std::isfinite(k_[t]) || !std::isfinite(chi0_[t]))
            throw std::invalid_argument("ImproperCosineSquared: supply finite K and chi0");
        phases_.push_back({std::cos(chi0_[t]), std::sin(chi0_[t])});
    }
}

void ImproperCosineSquared::build(const BuildContext& ctx)
{
    const auto width = ctx.frame.meta.get(kImproperPerAtom);
    const auto capacity = ctx.frame.capacity();
    if (width < 0 || (capacity && width > std::numeric_limits<int>::max() / 5 / capacity))
        throw std::length_error("ImproperCosineSquared: invalid improper capacity");
    cache_.flat.reserve(5 * width * capacity);
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), capacity);
}

namespace
{
using Batch = xsimd::batch<double>;
constexpr int width = Batch::size;

template <class T>
auto outer_bonds(const Box& box, const int* tuple, const StorageReal* x, const StorageReal* y, const StorageReal* z)
{
    using Vector = std::array<T, 3>;
    Vector a;
    Vector b;
    Vector k;

    if constexpr (std::is_same_v<T, Batch>)
    {
        using Id = xsimd::batch<std::int64_t>;
        int indices[4][width];
        for (int lane = 0; lane < width; ++lane)
        {
            for (int atom = 0; atom < 4; ++atom)
                indices[atom][lane] = tuple[5 * lane + atom];
        }
        const auto i = Id::load_unaligned(indices[0]);
        const auto j = Id::load_unaligned(indices[1]);
        const auto third = Id::load_unaligned(indices[2]);
        const auto l = Id::load_unaligned(indices[3]);
        const auto displacements = [&](int d, const StorageReal* p) {
            const auto center = Batch::gather(p, j);
            a[d] = center - Batch::gather(p, i);
            b[d] = Batch::gather(p, l) - center;
            k[d] = Batch::gather(p, third) - center;
        };
        displacements(0, x);
        displacements(1, y);
        displacements(2, z);
        box.min_image_batch(a[0], a[1], a[2]);
        box.min_image_batch(b[0], b[1], b[2]);
        box.min_image_batch(k[0], k[1], k[2]);
    }
    else
    {
        const auto offset = [&](int p, int origin) {
            Vector d{static_cast<double>(x[p]) - x[origin], static_cast<double>(y[p]) - y[origin],
                     static_cast<double>(z[p]) - z[origin]};
            box.min_image(d[0], d[1], d[2]);
            return d;
        };
        a = offset(tuple[1], tuple[0]);
        b = offset(tuple[3], tuple[1]);
        k = offset(tuple[2], tuple[1]);
    }
    // Select both K and L around the tuple owner J before subtracting.
    for (int d = 0; d < 3; ++d)
        b[d] -= k[d];
    return std::pair{a, b};
}

template <class T>
T coefficient(const int* tuple, const auto& value)
{
    if constexpr (std::is_same_v<T, Batch>)
    {
        double values[width];
        for (int lane = 0; lane < width; ++lane)
            values[lane] = value(tuple[5 * lane + 4]);
        return Batch::load_unaligned(values);
    }
    else
    {
        return value(tuple[4]);
    }
}

// A rejected batch is retried one tuple at a time. Keep the scalar
// rounding convention near the discontinuity at |c| = 1, where even
// a one-ulp change can trigger the 0.001 correction.
template <class T>
bool outer_cosine(T norm, T ab, T& c)
{
    if constexpr (std::is_same_v<T, Batch>)
    {
        if (!xsimd::all((norm > 0.) & xsimd::isfinite(norm)))
            return false;
        c = ab / norm;
        return xsimd::all(xsimd::abs(c) < 1. - 1e-6);
    }
    else
    {
        if (!(norm > 0 && std::isfinite(norm)))
            return false;
        c = ab / norm;
        if (!(std::abs(c) <= 1.05))
            return false;
        if (std::abs(c) > 1)
            c -= std::copysign(0.001, c);
        return true;
    }
}

template <class T>
auto unpack(T v)
{
    if constexpr (std::is_same_v<T, Batch>)
    {
        std::array<double, width> values;
        v.store_unaligned(values.data());
        return values;
    }
    else
    {
        return std::array{v};
    }
}
} // namespace

void ImproperCosineSquared::compute(const LaunchContext& ctx)
{
    internal::resolve_impropers(ctx, cache_, k_.size(), "ImproperCosineSquared");

    auto& frame = ctx.frame;
    const StorageReal* x = frame.span(kAtom_x);
    const StorageReal* y = frame.span(kAtom_y);
    const StorageReal* z = frame.span(kAtom_z);
    const int* tuples = cache_.flat.data();
    std::atomic<bool> invalid{false};

    // Batch the independent square roots and projections. Scatter in tuple
    // order because any of the four atoms can also occur in another lane.
    const auto evaluate = [&]<class T>(const int* tuple, md::ForceRows rows, double& energy, md::Voigt6& virial) {
        constexpr bool batched = std::is_same_v<T, Batch>;
        constexpr int lanes = batched ? width : 1;
        const auto [a, b] = outer_bonds<T>(frame.box, tuple, x, y, z);
        const T amplitude = coefficient<T>(tuple, [&](int t) { return k_[t]; });
        const T cosine = coefficient<T>(tuple, [&](int t) { return phases_[t].cosine; });
        const T sine = coefficient<T>(tuple, [&](int t) { return phases_[t].sine; });
        const auto dot = [](const auto& u, const auto& v) { return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]; };
        using std::sqrt;
        const T aa = dot(a, a);
        const T bb = dot(b, b);
        const T ab = dot(a, b);
        const T norm = sqrt(aa) * sqrt(bb);
        T c;
        if (!outer_cosine(norm, ab, c))
        {
            if constexpr (!batched)
                invalid.store(true, std::memory_order_relaxed);
            return false;
        }
        const T q = c * cosine + sqrt((1. - c) * (1. + c)) * sine;
        const T weight = amplitude * q;
        for (double e : unpack(0.5 * weight * q))
            energy += e;
        if (!ctx.forces_requested && !ctx.stress_requested)
            return true;

        // The prescribed multiplier of ∇c is K q, without sin(θ−δ)/sin θ.
        const T scale = weight / norm;
        const T left = ab / aa;
        const T right = ab / bb;
        std::array<double, lanes> fi[3];
        std::array<double, lanes> fk[3];
        for (int d = 0; d < 3; ++d)
        {
            fi[d] = unpack((b[d] - a[d] * left) * scale);
            fk[d] = unpack((a[d] - b[d] * right) * scale);
        }
        if (ctx.forces_requested)
        {
            for (int lane = 0; lane < lanes; ++lane)
            {
                const auto* r = tuple + 5 * std::ptrdiff_t{lane};
                const auto scatter = [&](double* f, int d) {
                    f[r[0]] += fi[d][lane];
                    f[r[1]] -= fi[d][lane];
                    f[r[2]] += fk[d][lane];
                    f[r[3]] -= fk[d][lane];
                };
                scatter(rows.fx, 0);
                scatter(rows.fy, 1);
                scatter(rows.fz, 2);
            }
        }
        if (ctx.stress_requested)
        {
            const auto ax = unpack(a[0]);
            const auto ay = unpack(a[1]);
            const auto az = unpack(a[2]);
            const auto bx = unpack(b[0]);
            const auto by = unpack(b[1]);
            const auto bz = unpack(b[2]);
            for (int l = 0; l < lanes; ++l)
            {
                virial.add_pair(-ax[l], -ay[l], -az[l], fi[0][l], fi[1][l], fi[2][l]);
                virial.add_pair(-bx[l], -by[l], -bz[l], fk[0][l], fk[1][l], fk[2][l]);
            }
        }
        return true;
    };

    const int n = static_cast<int>(cache_.flat.size() / 5);
    md::ForcePass pass(ctx);
    pass.for_each_chunk(
        n, cache_.rows, md::ForcePass::kMinTermsPerThread, [&](int, int) { return std::pair{0, cache_.rows}; },
        [&](int chunk, int begin, int end, md::ForceRows rows) {
            double energy = 0;
            md::Voigt6 virial;
            std::ptrdiff_t m = begin;
            if (frame.box.is_orthorhombic())
            {
                for (; end - m >= width; m += width)
                {
                    if (!evaluate.template operator()<Batch>(tuples + 5 * m, rows, energy, virial))
                    {
                        for (int lane = 0; lane < width; ++lane)
                            evaluate.template operator()<double>(tuples + 5 * (m + lane), rows, energy, virial);
                    }
                }
            }
            for (; m < end; ++m)
                evaluate.template operator()<double>(tuples + 5 * m, rows, energy, virial);
            pass.store(chunk, energy, virial);
        });
    if (invalid.load(std::memory_order_relaxed))
        throw std::runtime_error("ImproperCosineSquared: supply finite, nonzero outer bonds");
    const double energy = pass.energy();
    frame.meta.get(kEnergy) += energy;
    frame.meta.get(kEnergyImproper) += energy;
    if (ctx.stress_requested)
        pass.virial().flush_to(frame.meta.get(kStress));
}

void ImproperCosineSquared::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
