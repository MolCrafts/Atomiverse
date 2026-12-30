#include "atomiverse/cpu/longrange/multilevel_summation.h"

#include "atomiverse/cpu/potentials/pair_loop.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu
{
namespace
{
using Shape = std::array<int, 3>;
using Point = std::array<double, 3>;
using Batch = xsimd::batch<double>;

// Hardy, Stone & Schulten, Parallel Computing 35 (2009), Eqs. 4, 7.
// Inside b, G_b = P(1-r²/b²)/b. Differentiate the same Horner recursion
// to get -G_b'(r)/r, including its finite limit at zero.
constexpr std::array coefficients{1., .5, .375, .3125, .2734375, .24609375};

template <typename T>
std::pair<T, T> smooth(T r2, double inv, int degree)
{
    const T t = T(1.) - r2 * (inv * inv);
    T value(coefficients[degree]);
    T slope(0.);
    for (int k = degree - 1; k >= 0; --k)
    {
        slope = slope * t + value;
        value = value * t + coefficients[k];
    }
    return {value * inv, slope * (2 * inv * inv * inv)};
}

struct Correction
{
    const StorageReal* q;
    double factor;
    double cutoff;
    int degree;

    [[nodiscard]] double cutoff_sq() const { return cutoff * cutoff; }
    [[nodiscard]] double row(int i) const { return factor * q[i]; }
    [[nodiscard]] bool singular_at_zero(int /*j*/) const { return true; }

    void prepare(double /*qi*/, const double* r2, int n, md::PairChunk& chunk) const
    {
        int k = 0;
        constexpr int width = Batch::size;
        for (; k + width <= n; k += width)
        {
            const Batch rr = Batch::load_unaligned(r2 + k);
            const Batch inv = 1. / xsimd::sqrt(rr);
            const auto [g, f] = smooth(rr, 1. / cutoff, degree);
            (inv - g).store_unaligned(chunk.a + k);
            (inv * inv * inv - f).store_unaligned(chunk.b + k);
        }
        for (; k < n; ++k)
        {
            const double inv = 1. / std::sqrt(r2[k]);
            const auto [g, f] = smooth(r2[k], 1. / cutoff, degree);
            chunk.a[k] = inv - g;
            chunk.b[k] = inv * inv * inv - f;
        }
    }

    md::PairTerm operator()(double qi, const md::PairSite& site, const md::PairChunk& chunk) const
    {
        const double qq = qi * q[site.j];
        return {qq * chunk.b[site.k], qq * chunk.a[site.k]};
    }
};

struct Weights
{
    std::array<double, 10> w{}, derivative{};
};

// Blend the two degree m = p-2 cardinal interpolants centred at 0 and 1.
// At node i in either stencil, L_i(u) = prod_{j<i}(u-j) prod_{j>i}(j-u)
// / (i! (m-i)!). Prefix and suffix products and their derivatives give
// all p weights in O(p), without dividing by a distance at a grid point.
Weights cardinal(double t, int p)
{
    static constexpr std::array inverse_factorial{1.,       1.,       .5,        1. / 6,    1. / 24,
                                                  1. / 120, 1. / 720, 1. / 5040, 1. / 40320};
    Weights result;
    const int m = p - 2;
    for (int side = 0; side < 2; ++side)
    {
        const int origin = m / 2 - side;
        Weights prefix;
        prefix.w[0] = side == 0 ? 1 - t : t;
        prefix.derivative[0] = side == 0 ? -1. : 1.;
        for (int i = 0; i < m; ++i)
        {
            const double term = t + (origin - i);
            prefix.w[i + 1] = prefix.w[i] * term;
            prefix.derivative[i + 1] = prefix.derivative[i] * term + prefix.w[i];
        }
        double suffix = 1.;
        double slope = 0.;
        for (int i = m; i >= 0; --i)
        {
            const double scale = inverse_factorial[i] * inverse_factorial[m - i];
            result.w[side + i] += scale * (prefix.w[i] * suffix);
            result.derivative[side + i] += scale * (prefix.derivative[i] * suffix + prefix.w[i] * slope);
            const double term = (i - origin) - t;
            slope = slope * term - suffix;
            suffix *= term;
        }
    }
    return result;
}

int volume(Shape size)
{
    int count = 1;
    for (int n : size)
    {
        if (n > std::numeric_limits<int>::max() / count)
            throw std::invalid_argument("MultilevelSummation: padded mesh exceeds grid index range");
        count *= n;
    }
    return count;
}

struct Tap
{
    int fine, coarse;
    double weight;
};

// Restrict one axis at a time. Each tap applies to a contiguous inner
// block, and the reverse pass accumulates the identical entries of R^T.
struct Transfer
{
    int inner{}, outer{}, fine_stride{}, coarse_stride{};
    std::vector<Tap> taps;

    template <bool Reverse>
    void apply(double* fine, double* coarse) const
    {
        if constexpr (!Reverse)
            std::fill_n(coarse, coarse_stride * outer, 0.);
        for (int block = 0; block < outer; ++block)
        {
            for (auto [i, j, weight] : taps)
            {
                for (int k = 0; k < inner; ++k)
                {
                    if constexpr (Reverse)
                    {
                        fine[i + k] += weight * coarse[j + k];
                    }
                    else
                    {
                        coarse[j + k] += weight * fine[i + k];
                    }
                }
            }
            fine += fine_stride;
            coarse += coarse_stride;
        }
    }
};

struct Offset
{
    int start, other;
    Shape extent;
    double kernel;
    md::Voigt6 virial;
};

// Level l holds Q_l and V_l. K_l = G_b - G_2b for b = 2^l a, and the top
// holds G_b alone. With Q_{l+1} = R Q_l, the derivative of the quadratic
// energy sum_l Q_l^T K_l Q_l / 2 is V_l = K_l Q_l + R^T V_{l+1}.
// Three separable passes cost O(p) per node, and fixed a/h bounds the
// convolution work per node away from the bounded all-pairs top grid.
struct Grid
{
    Shape size{};
    int padding{};
    std::vector<double> charge, potential;
    std::vector<Offset> offsets;
    std::array<Transfer, 3> transfer;
    std::array<std::vector<double>, 2> scratch;

    void connect(const Grid& next, Shape intervals, int order)
    {
        const auto half = cardinal(.5, order);
        Shape shape = size;
        for (int d = 0; d < 3; ++d)
        {
            auto& pass = transfer[d];
            pass.inner = d == 0 ? 1 : d == 1 ? shape[0] : shape[0] * shape[1];
            pass.fine_stride = pass.inner * shape[d];
            pass.outer = volume(shape) / pass.fine_stride;
            shape[d] = next.size[d];
            const int count = volume(shape);
            pass.coarse_stride = count / pass.outer;
            if (d < 2)
                scratch[d].resize(count);
            for (int i = 0; i < size[d]; ++i)
            {
                const int x = i - padding;
                // Shift before division so negative padded indices round down.
                const int j = intervals[d] == 1 ? x + next.padding : (x + 2 * next.padding) / 2;
                if (intervals[d] == 1 || x % 2 == 0)
                {
                    pass.taps.push_back({i * pass.inner, j * pass.inner, 1.});
                    continue;
                }
                for (int k = 0; k < order; ++k)
                {
                    const int target = j + 1 - order / 2 + k;
                    if (target >= 0 && target < shape[d])
                        pass.taps.push_back({i * pass.inner, target * pass.inner, half.w[k]});
                }
            }
        }
    }

    template <bool Reverse>
    void exchange(Grid& coarse)
    {
        double* a = scratch[0].data();
        double* b = scratch[1].data();
        if constexpr (Reverse)
        {
            std::ranges::fill(scratch[0], 0.);
            std::ranges::fill(scratch[1], 0.);
            transfer[2].apply<true>(b, coarse.potential.data());
            transfer[1].apply<true>(a, b);
            transfer[0].apply<true>(potential.data(), a);
        }
        else
        {
            transfer[0].apply<false>(charge.data(), a);
            transfer[1].apply<false>(a, b);
            transfer[2].apply<false>(b, coarse.charge.data());
        }
    }

    void tabulate(Shape limit, Point spacing, double b, int degree, bool top)
    {
        for (int d = 0; d < 3; ++d)
            limit[d] = top ? size[d] - 1 : std::min(limit[d], size[d] - 1);
        for (int z = 0; z <= limit[2]; ++z)
        {
            for (int y = z == 0 ? 0 : -limit[1]; y <= limit[1]; ++y)
            {
                for (int x = z == 0 && y == 0 ? 0 : -limit[0]; x <= limit[0]; ++x)
                {
                    const double dx = x * spacing[0];
                    const double dy = y * spacing[1];
                    const double dz = z * spacing[2];
                    const double rr = dx * dx + dy * dy + dz * dz;
                    if (!top && rr >= 4 * b * b)
                        continue;
                    auto [g, f] = smooth(rr, 1. / b, degree);
                    if (rr > b * b)
                    {
                        g = 1. / std::sqrt(rr);
                        f = g * g * g;
                    }
                    if (!top)
                    {
                        const auto [g2, f2] = smooth(rr, .5 / b, degree);
                        g -= g2;
                        f -= f2;
                    }
                    const int start = std::max(-x, 0) + size[0] * std::max(-y, 0);
                    const int other = std::max(x, 0) + size[0] * (std::max(y, 0) + size[1] * z);
                    Offset entry{start, other, {size[0] - std::abs(x), size[1] - std::abs(y), size[2] - z}, g, {}};
                    entry.virial.add_pair(dx, dy, dz, f * dx, f * dy, f * dz);
                    offsets.push_back(entry);
                }
            }
        }
    }

    // A displacement has just one charge correlation sum_i Q_i Q_{i+d}.
    // Use it for all six virials and the energy. Both potentials receive
    // the off-diagonal interaction. SIMD changes the reduction order
    // (tested at 1e-8 relative, 1e-12 absolute for symmetry zeros).
    double correlate(const Offset& entry)
    {
        Batch sums(0.);
        double tail = 0.;
        constexpr int width = Batch::size;
        for (int z = 0; z < entry.extent[2]; ++z)
        {
            for (int y = 0; y < entry.extent[1]; ++y)
            {
                const int row = (z * size[1] + y) * size[0];
                const int i = entry.start + row;
                const int j = entry.other + row;
                int x = 0;
                for (; x + width <= entry.extent[0]; x += width)
                {
                    const Batch u = Batch::load_unaligned(&charge[i + x]);
                    const Batch v = Batch::load_unaligned(&charge[j + x]);
                    sums += u * v;
                    double* a = &potential[i + x];
                    double* b = &potential[j + x];
                    (Batch::load_unaligned(a) + entry.kernel * v).store_unaligned(a);
                    (Batch::load_unaligned(b) + entry.kernel * u).store_unaligned(b);
                }
                for (; x < entry.extent[0]; ++x)
                {
                    tail += charge[i + x] * charge[j + x];
                    potential[i + x] += entry.kernel * charge[j + x];
                    potential[j + x] += entry.kernel * charge[i + x];
                }
            }
        }
        return xsimd::reduce_add(sums) + tail;
    }

    void convolve(md::PairTotals& totals, double factor, bool stress)
    {
        const double diagonal = offsets.front().kernel;
        double norm = 0.;
        for (std::size_t i = 0; i < charge.size(); ++i)
        {
            potential[i] = diagonal * charge[i];
            norm += charge[i] * charge[i];
        }
        totals.energy += .5 * factor * diagonal * norm;
        for (std::size_t k = 1; k < offsets.size(); ++k)
        {
            const auto& entry = offsets[k];
            const double product = factor * correlate(entry);
            totals.energy += product * entry.kernel;
            if (stress)
            {
                for (int d = 0; d < 6; ++d)
                    totals.virial.v[d] += product * entry.virial.v[d];
            }
        }
    }
};

struct Stencil
{
    int start{};
    std::array<Weights, 3> axes;

    template <bool Gather>
    Point interpolate(Grid& grid, int order, double q) const
    {
        Point gradient{};
        const auto& [x, y, z] = axes;
        for (int k = 0; k < order; ++k)
        {
            for (int j = 0; j < order; ++j)
            {
                const int row = start + grid.size[0] * (j + grid.size[1] * k);
                const double yz = y.w[j] * z.w[k];
                double line = 0.;
                double slope = 0.;
                for (int i = 0; i < order; ++i)
                {
                    if constexpr (Gather)
                    {
                        line += grid.potential[row + i] * x.w[i];
                        slope += grid.potential[row + i] * x.derivative[i];
                    }
                    else
                    {
                        grid.charge[row + i] += q * yz * x.w[i];
                    }
                }
                if constexpr (Gather)
                {
                    gradient[0] += slope * yz;
                    gradient[1] += line * y.derivative[j] * z.w[k];
                    gradient[2] += line * y.w[j] * z.derivative[k];
                }
            }
        }
        return gradient;
    }
};

Point cell_lengths(const Box& box)
{
    Point lengths{box.length(0), box.length(1), box.length(2)};
    if (!box.is_orthorhombic() || box.periodic() != std::array{false, false, false} ||
        !std::ranges::all_of(lengths, [](double a) { return a > 0. && std::isfinite(a); }))
        throw std::invalid_argument("MultilevelSummation requires an open finite orthorhombic box");
    return lengths;
}
} // namespace

struct MultilevelSummation::State
{
    md::PairLoop pairs;
    Point lengths{}, inverse_spacing{};
    std::vector<Grid> levels;
    std::vector<Stencil> stencils;
};

MultilevelSummation::MultilevelSummation(double cutoff, Shape mesh, int order)
    : PairPotential(cutoff), mesh_(mesh), order_(order)
{
    if (!(cutoff > 0.) || !std::isfinite(cutoff * cutoff) || cutoff * cutoff == 0.)
        throw std::invalid_argument("MultilevelSummation requires a finite positive cutoff");
    if (order < 4 || order > 10 || order % 2 != 0)
        throw std::invalid_argument("MultilevelSummation order must be 4, 6, 8 or 10");
    for (int n : mesh)
    {
        if (n <= 0 || !std::has_single_bit(static_cast<unsigned>(n)))
            throw std::invalid_argument("MultilevelSummation mesh dimensions must be powers of two");
    }
    volume({mesh[0] + order - 1, mesh[1] + order - 1, mesh[2] + order - 1});
}

MultilevelSummation::MultilevelSummation(MultilevelSummation&&) noexcept = default;
MultilevelSummation::~MultilevelSummation() = default;

void MultilevelSummation::build(const BuildContext& ctx)
{
    if (multi_rank_dd(ctx.runtime) || ctx.frame.nghost() != 0)
        throw std::invalid_argument("MultilevelSummation requires one complete frame without ghosts");
    if (!ctx.frame.has("atoms", "charge"))
        throw std::invalid_argument("MultilevelSummation requires atoms.charge");
    state_ = std::make_unique<State>();
    auto& s = *state_;
    s.lengths = cell_lengths(ctx.frame.box);
    s.pairs.build(ctx);
    s.stencils.resize(ctx.frame.capacity());
    Shape limit{};
    for (int d = 0; d < 3; ++d)
    {
        s.inverse_spacing[d] = mesh_[d] / s.lengths[d];
        limit[d] = static_cast<int>(std::min(2 * pair_cutoff() * s.inverse_spacing[d], mesh_[d] + 2. * order_));
    }
    Shape intervals = mesh_;
    const int margin = order_ / 2 - 1;
    int padding = margin;
    double radius = pair_cutoff();
    s.levels.resize(std::bit_width(static_cast<unsigned>(std::ranges::max(mesh_))));
    for (auto& level : s.levels)
    {
        Point spacing{};
        level.padding = padding;
        for (int d = 0; d < 3; ++d)
        {
            level.size[d] = intervals[d] + 2 * padding + 1;
            spacing[d] = s.lengths[d] / intervals[d];
        }
        const int count = volume(level.size);
        level.charge.resize(count);
        level.potential.resize(count);
        level.tabulate(limit, spacing, radius, order_ / 2, &level == &s.levels.back());
        for (int& n : intervals)
            n = std::max(1, n / 2);
        padding = (padding + 1) / 2 + margin;
        radius *= 2;
    }
    intervals = mesh_;
    for (std::size_t k = 1; k < s.levels.size(); ++k)
    {
        s.levels[k - 1].connect(s.levels[k], intervals, order_);
        for (int& n : intervals)
            n = std::max(1, n / 2);
    }
}

void MultilevelSummation::compute(const LaunchContext& ctx)
{
    auto& s = *state_;
    auto& frame = ctx.frame;
    if (s.lengths != cell_lengths(frame.box) || std::cmp_greater(frame.nlocal(), s.stencils.size()))
        throw std::invalid_argument("MultilevelSummation: rebuild after changing the cell or growing the frame");
    const auto& atoms = std::as_const(frame);
    const StorageReal* q = atoms.span(kAtom_charge);
    const std::array<const StorageReal*, 3> position{atoms.span(kAtom_x), atoms.span(kAtom_y), atoms.span(kAtom_z)};
    const double factor = ctx.runtime.units.coulomb_constant();
    auto& fine = s.levels.front();
    std::ranges::fill(fine.charge, 0.);
    double net = 0.;
    double self = 0.;
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const double qi = q[i];
        net += qi;
        self += qi * qi;
        auto& stencil = s.stencils[i];
        Shape start{};
        for (int d = 0; d < 3; ++d)
        {
            const double x = position[d][i];
            if (!(x >= 0. && x < s.lengths[d]))
                throw std::invalid_argument("MultilevelSummation: put every ion inside the box [0,L)");
            const double u = x * s.inverse_spacing[d];
            start[d] = std::min(static_cast<int>(u), mesh_[d] - 1);
            stencil.axes[d] = cardinal(u - start[d], order_);
        }
        // The finest padding exactly cancels the 1-order/2 stencil offset.
        stencil.start = start[0] + fine.size[0] * (start[1] + fine.size[1] * start[2]);
        stencil.interpolate<false>(fine, order_, qi);
    }
    if (!std::isfinite(net) || std::abs(net) > ctx.runtime.units.charge_from_electron(1.e-5))
        throw std::invalid_argument("MultilevelSummation requires finite charges and a neutral system");
    const int degree = order_ / 2;
    auto totals = s.pairs.run(ctx, Correction{q, factor, pair_cutoff(), degree}, "MultilevelSummation");
    totals.energy -= .5 * factor * smooth(0., 1. / pair_cutoff(), degree).first * self;
    for (std::size_t k = 1; k < s.levels.size(); ++k)
        s.levels[k - 1].exchange<false>(s.levels[k]);
    for (auto& level : s.levels)
        level.convolve(totals, factor, ctx.stress_requested);
    totals.flush_to(ctx);
    if (!ctx.forces_requested)
        return;
    for (std::size_t k = s.levels.size() - 1; k > 0; --k)
        s.levels[k - 1].exchange<true>(s.levels[k]);
    const std::array<AccReal*, 3> force{frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const auto gradient = s.stencils[i].interpolate<true>(fine, order_, q[i]);
        for (int d = 0; d < 3; ++d)
            force[d][i] -= factor * q[i] * gradient[d] * s.inverse_spacing[d];
    }
}

void MultilevelSummation::destroy(const DestroyContext& /*ctx*/) { state_.reset(); }
} // namespace ATV::cpu
