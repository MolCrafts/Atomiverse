// Ziegler–Biersack–Littmark screened nuclear repulsion with a switched cutoff.
#include "atomiverse/cpu/potentials/pair_zbl.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

// Keep the products and sums separate (no contraction) in the cutoff
// cancellation.
#ifdef __clang__
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace ATV::cpu
{
namespace
{
constexpr double weights[] = {0.02817, 0.28022, 0.50986, 0.18175};
constexpr double decay[] = {0.20162, 0.40290, 0.94229, 3.19980};
// Coulomb constant in eV Angstrom. Convert the complete switched interaction to
// the run's Coulomb scale after cancellation.
constexpr double metal_scale = 14.399645;

constexpr int bins = 1024;
struct Screening
{
    double value, slope, first_moment, second_moment;
    static Screening direct(double r, double inv)
    {
        double value = 0;
        double slope = 0;
        double first = 0;
        double second = 0;
        for (int m = 0; m < 4; ++m)
        {
            const double lambda = decay[m] * inv;
            const double exponential = std::exp(-lambda * r);
            const double term = weights[m] * exponential;
            value += term;
            // dzbldr and d2zbldr2 round these products differently.
            slope -= weights[m] * lambda * exponential;
            first += term * lambda;
            second += term * lambda * lambda;
        }
        return {value, slope, first, second};
    }
};
} // namespace
PairZBL::PairZBL(double inner, double outer) : inner_(inner), cutoff_(outer)
{
    if (!(inner > 0 && inner < outer && std::isfinite(outer * outer)))
        throw std::invalid_argument("zbl requires finite radii 0 < inner < outer");
}
std::span<const GhostField> PairZBL::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_atomic_number, "PairZBL")};
    return fields;
}
void PairZBL::build(const BuildContext& ctx)
{
    loop_.build(ctx);
    const auto& units = ctx.runtime.units;
    (void)units.physical();
    const double angstrom = units.length_from_angstrom(1.);
    const double r = cutoff_;
    const double h = r - inner_;
    // Include every possible incoming species after domain migration.
    table_.resize(std::size_t{stride} * stride);
    intervals_.clear();
    bool present[stride]{};
    if (ctx.frame.has(kAtom_atomic_number.block, kAtom_atomic_number.key))
    {
        const auto z = ctx.frame.span(kAtom_atomic_number);
        for (int i = 0; i < ctx.frame.nlocal(); ++i)
        {
            if (z[i] > 0 && z[i] < stride)
                present[z[i]] = true;
        }
    }
    const auto count = std::count(std::begin(present), std::end(present), true);
    intervals_.reserve(count * (count + 1) / 2 * bins);
    double powers[stride];
    for (int i = 1; i < stride; ++i)
        powers[i] = std::pow(i, 0.23);
    const double q = 1 / r;
    for (int i = 1; i < stride; ++i)
    {
        for (int j = 1; j <= i; ++j)
        {
            const double k = i * j * metal_scale;
            const double inv = (powers[i] + powers[j]) / (0.46850 * angstrom);
            const auto s = Screening::direct(r, inv);
            const double v = k * s.value * q;
            const double d = k * (s.slope - s.value * q) * q;
            const double dd = k * (s.second_moment + 2 * s.first_moment * q + 2 * s.value * q * q) * q;
            Entry e{k, inv, (-3 * d + h * dd) / (h * h), (2 * d - h * dd) / (h * h * h),
                    -v + (h / 2) * d - (h * h / 12) * dd};
            if (!std::isfinite(e.a) || !std::isfinite(e.b) || !std::isfinite(e.c))
                throw std::invalid_argument("zbl switch cannot be represented for these radii");
            if (present[i] && present[j] && inv * r <= 64)
                tabulate(e);
            table_[i * stride + j] = table_[j * stride + i] = e;
        }
    }
}

void PairZBL::tabulate(Entry& e)
{
    const double width = cutoff_ * cutoff_ / bins;
    const double limit = cutoff_ - (cutoff_ - inner_) / 64;
    e.offset = static_cast<int>(intervals_.size());
    intervals_.resize(intervals_.size() + bins);
    // Expand in u = (r² - y)/y. Avoid the pole, the bin
    // containing the switch onset and the cancelling endpoint.
    for (int b = 64; b < bins; ++b)
    {
        if ((b + 1) * width > limit * limit)
            break;
        if (b * width <= inner_ * inner_ && (b + 1) * width >= inner_ * inner_)
            continue;
        auto& bin = intervals_[e.offset + b];
        const double y = (b + 0.5) * width;
        const double radius = std::sqrt(y);
        auto& c = bin.energy;
        // Each screened Coulomb term satisfies
        // 4(1+u) f'' + 6 f' = (lambda * radius)^2 f.
        for (int m = 0; m < 4; ++m)
        {
            const double l = decay[m] * e.inverse_length * radius;
            double prev = e.scale * weights[m] * std::exp(-l) / radius;
            double cur = -0.5 * (1 + l) * prev;
            c[0] += prev;
            c[1] += cur;
            for (int n = 2; n < 8; ++n)
            {
                const double next = (l * l * prev - (n - 1) * (4 * n - 2) * cur) / (4 * n * (n - 1));
                c[n] += next;
                prev = cur;
                cur = next;
            }
        }
        c[0] += e.c;
        if (radius > inner_)
        {
            const double t = radius - inner_;
            c[0] += t * t * t * (e.a / 3 + t * (e.b / 4));
            // Integrate y/2 times (A t² + B t³)/r using
            // the binomial series for r and 1/r.
            double root = radius;
            double reciprocal = 1 / radius;
            for (int n = 0; n < 7; ++n)
            {
                const double slope = n == 0 ? t * t * (e.a + t * e.b) / radius
                                            : (n == 1 ? e.b * y : 0) + (e.a - 3 * inner_ * e.b) * root +
                                                  inner_ * inner_ * (e.a - inner_ * e.b) * reciprocal;
                c[n + 1] += 0.5 * y * slope / (n + 1);
                root *= (0.5 - n) / (n + 1);
                reciprocal *= (-0.5 - n) / (n + 1);
            }
        }
        // Change variables to a displacement in bin widths.
        double scale = width / y;
        for (int n = 1; n < 8; ++n)
        {
            c[n] *= scale;
            scale *= width / y;
        }
    }
}

void PairZBL::launch(const LaunchContext& ctx)
{
    const auto& f = ctx.frame;
    const auto z = f.span(kAtom_atomic_number);
    for (int i = 0; i < f.n_total(); ++i)
    {
        if (z[i] <= 0 || z[i] >= stride)
            throw std::invalid_argument("zbl requires atoms.atomic_number in 1..118");
    }
    struct Kernel
    {
        const Entry* table;
        const int* z;
        const Interval* intervals;
        double inner, rc2, index_scale, conversion;
        [[nodiscard]] double cutoff_sq() const { return rc2; }
        [[nodiscard]] const Entry* row(int i) const { return table + std::ptrdiff_t{stride} * z[i]; }
        [[nodiscard]] bool singular_at_zero(int /*unused*/, int /*unused*/) const { return true; }
        md::PairTerm operator()(const Entry* row, const md::PairSite& p, const md::PairChunk& /*unused*/) const
        {
            const auto& e = row[z[p.j]];
            if (e.offset >= 0 && p.r2 < rc2)
            {
                const double x = p.r2 * index_scale;
                const int b = std::min(bins - 1, static_cast<int>(x));
                const auto& c = intervals[e.offset + b].energy;
                // Unpopulated intervals have zero slope. ZBL is repulsive.
                if (c[1] != 0)
                {
                    const double u = x - (b + 0.5);
                    // P(u) = E(u²) + u O(u²). Evaluate the two cubics
                    // and their derivatives in independent Horner chains.
                    const double v = u * u;
                    double even = c[6];
                    double odd = c[7];
                    double de = 0;
                    double dodd = 0;
                    for (int n = 4; n >= 0; n -= 2)
                    {
                        de = std::fma(de, v, even);
                        dodd = std::fma(dodd, v, odd);
                        even = std::fma(even, v, c[n]);
                        odd = std::fma(odd, v, c[n + 1]);
                    }
                    const double value = std::fma(u, odd, even);
                    const double slope = std::fma(2 * u, std::fma(u, dodd, de), odd);
                    return {-2 * index_scale * slope * conversion, value * conversion};
                }
            }
            const double r = std::sqrt(p.r2);
            const double q = 1 / r;
            const auto s = Screening::direct(r, e.inverse_length);
            const double t = std::max(0., r - inner);
            const double derivative = e.scale * (s.slope - s.value * q) * q + t * t * (e.a + t * e.b);
            const double energy = e.scale * s.value * q + e.c + t * t * t * (e.a / 3 + (e.b / 4) * t);
            return {-q * derivative * conversion, energy * conversion};
        }
    };
    const auto& units = ctx.runtime.units;
    const double angstrom = units.length_from_angstrom(1.);
    const Kernel kernel{table_.data(),
                        z.data(),
                        intervals_.data(),
                        inner_,
                        cutoff_ * cutoff_,
                        bins / (cutoff_ * cutoff_),
                        units.two_charge_force() * angstrom * angstrom / metal_scale};
    const auto* list = md::PairLoop::covering_list(ctx, kernel.rc2);
    if (!list)
        throw std::runtime_error("zbl requires a NeighborList covering outer");
    loop_.run(ctx, md::PairRows::of(*list), kernel).flush_to(ctx);
}
} // namespace ATV::cpu
