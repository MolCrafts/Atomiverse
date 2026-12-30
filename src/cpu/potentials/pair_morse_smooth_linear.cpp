#include "atomiverse/cpu/potentials/pair_morse_smooth_linear.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu
{
struct PairMorseSmoothLinear::Kernel
{
    using B = xsimd::batch<double>;
    static constexpr int lanes = B::size;
    const Entry* table;
    std::size_t width;
    const int* type;
    double outer;
    const double* scales;

    [[nodiscard]] double cutoff_sq() const { return outer; }
    [[nodiscard]] const Entry* row(int i) const { return type ? table + width * type[i] : table; }
    [[nodiscard]] bool singular_at_zero(int i, int j) const { return row(i)[type ? type[j] : 0].depth != 0; }

    // Subtract the tangent U(c) + (r-c) U'(c) of U = D x (x-2).
    // The force multiplier is [2 D alpha x (x-1) + U'(c)] / r.
    static std::pair<B, B> radial(B r2, B depth, B alpha, B r0, B cutoff, B cutoff2, B amplitude, B offset, B slope)
    {
        const auto active = (r2 < cutoff2) & (depth != B(0.));
        const B r = xsimd::sqrt(xsimd::select(active, r2, B(1.)));
        const B x = xsimd::exp(xsimd::select(active, alpha, B(0.)) * (r0 - r));
        const B force = (amplitude * x * (x - 1.) + slope) / r;
        const B energy = depth * x * (x - 2.) - offset - (r - cutoff) * slope;
        return {xsimd::select(active, force, B(0.)), xsimd::select(active, energy, B(0.))};
    }

    static std::pair<B, B> uniform(const Entry& e, B r2)
    {
        return radial(r2, B(e.depth), B(e.alpha), B(e.r0), B(e.cutoff), B(e.cutoff_sq), B(e.amplitude), B(e.offset),
                      B(e.slope));
    }

    md::PairTerm term(const Entry* ri, int j, double weight, double r2) const
    {
        const auto [force, energy] = uniform(ri[type ? type[j] : 0], B(r2));
        return {weight * force.get(0), weight * energy.get(0)};
    }

    void prepare(const Entry* ri, const double* r2, const int* js, int count, md::PairChunk& chunk) const
    {
        if (!type)
        {
            for (int k = 0; k < count; k += lanes)
            {
                B distance2 = B::load_unaligned(r2 + k);
                if (k + lanes > count)
                {
                    alignas(B) double tail[lanes];
                    std::copy_n(r2 + k, count - k, tail);
                    std::fill(tail + (count - k), tail + lanes, ri->cutoff_sq);
                    distance2 = B::load_aligned(tail);
                }
                const auto [force, energy] = uniform(*ri, distance2);
                force.store_aligned(chunk.a + k);
                energy.store_aligned(chunk.b + k);
            }
            return;
        }
        for (int k = 0; k < count; k += lanes)
        {
            // PairLoop pads distances only. Zero entries deactivate unused lanes.
            alignas(B) double depth[lanes];
            alignas(B) double alpha[lanes];
            alignas(B) double r0[lanes];
            alignas(B) double cutoff[lanes];
            alignas(B) double cutoff2[lanes];
            alignas(B) double amplitude[lanes];
            alignas(B) double offset[lanes];
            alignas(B) double slope[lanes];
            for (int lane = 0; lane < lanes; ++lane)
            {
                const auto e = k + lane < count ? ri[type[js[k + lane]]] : Entry{};
                depth[lane] = e.depth;
                alpha[lane] = e.alpha;
                r0[lane] = e.r0;
                cutoff[lane] = e.cutoff;
                cutoff2[lane] = e.cutoff_sq;
                amplitude[lane] = e.amplitude;
                offset[lane] = e.offset;
                slope[lane] = e.slope;
            }
            const auto [force, energy] =
                radial(B::load_unaligned(r2 + k), B::load_aligned(depth), B::load_aligned(alpha), B::load_aligned(r0),
                       B::load_aligned(cutoff), B::load_aligned(cutoff2), B::load_aligned(amplitude),
                       B::load_aligned(offset), B::load_aligned(slope));
            force.store_aligned(chunk.a + k);
            energy.store_aligned(chunk.b + k);
        }
    }

    md::PairTerm operator()(const Entry* /*unused*/, const md::PairSite& p, const md::PairChunk& chunk) const
    {
        const double w = scales ? scales[p.entry] : 1;
        return {w * chunk.a[p.k], w * chunk.b[p.k]};
    }
};

PairMorseSmoothLinear::PairMorseSmoothLinear(double D, double alpha, double r0, double cutoff,
                                             std::array<double, 3> special)
    : PairMorseSmoothLinear({{{0, 0}, {D, alpha, r0}}}, cutoff, special)
{
    width_ = 0;
}

PairMorseSmoothLinear::PairMorseSmoothLinear(const std::map<std::pair<int, int>, std::vector<double>>& coeffs,
                                             double cutoff, std::array<double, 3> special)
    : PairPotential(0), coeffs_(coeffs), weights_(special)
{
    if (!(cutoff > 0 && std::isnormal(cutoff * cutoff)) || coeffs.empty())
        throw std::invalid_argument("morse/smooth/linear needs coefficients and a positive finite cutoff");
    for (double w : special)
    {
        if (!(w >= 0 && w <= 1))
            throw std::invalid_argument("morse/smooth/linear requires special weights in [0,1]");
    }
    for (auto& [key, v] : coeffs_)
    {
        const auto [i, j] = key;
        if (i < 0 || j < 0 || (i != j && coeffs.contains({j, i})))
            throw std::invalid_argument("morse/smooth/linear needs unique unordered nonnegative type pairs");
        width_ = std::max(width_, static_cast<std::size_t>(std::max(i, j)) + 1);
        if (v.size() == 3)
            v.push_back(cutoff);
        if (v.size() != 4 || !(v[0] >= 0 && v[1] > 0 && v[2] > 0 && v[3] > 0) ||
            !std::ranges::all_of(v, [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument("morse/smooth/linear needs finite D >= 0, alpha, r0 and cutoff > 0");
    }
    if (width_ > table_.max_size() / width_ || coeffs.size() != width_ * (width_ + 1) / 2)
        throw std::invalid_argument("morse/smooth/linear requires a complete table of type pairs starting at zero");
    table_.resize(width_ * width_);
    double largest = 0;
    for (const auto& [key, v] : coeffs_)
    {
        const auto [i, j] = key;
        const double q = v[0] == 0 ? 0 : std::exp(v[1] * (v[2] - v[3]));
        const double a = 2 * v[0] * v[1];
        const Entry e{v[0], v[1], v[2], v[3], v[3] * v[3], a, v[0] * q * (q - 2), a * q * (1 - q)};
        if (!std::isnormal(e.cutoff_sq) || !std::isfinite(e.offset) || !std::isfinite(e.slope) ||
            !std::isfinite(e.cutoff * e.slope) || (e.depth > 0 && !std::isnormal(a)))
            throw std::invalid_argument("morse/smooth/linear cannot represent derived coefficients");
        table_[i * width_ + j] = table_[j * width_ + i] = e;
        largest = std::max(largest, e.cutoff);
    }
    set_pair_cutoff_(largest);
}

std::span<const GhostField> PairMorseSmoothLinear::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_type, "PairMorseSmoothLinear")};
    if (width_)
        return fields;
    return {};
}

void PairMorseSmoothLinear::build(const BuildContext& ctx)
{
    loop_.build(ctx);
    special_.build(ctx.frame, weights_[0], weights_[1], weights_[2]);
}

void PairMorseSmoothLinear::compute(const LaunchContext& ctx)
{
    const auto& f = ctx.frame;
    const int* types = nullptr;
    if (width_)
    {
        if (!f.has("atoms", kAtom_type.key))
            throw std::invalid_argument("morse/smooth/linear requires atoms.type_id for typed coefficients");
        types = f.span(kAtom_type).data();
        for (int i = 0; i < f.n_total(); ++i)
        {
            if (static_cast<std::size_t>(types[i]) >= width_)
                throw std::invalid_argument("morse/smooth/linear needs coefficients for every atoms.type_id");
        }
    }
    const double rc2 = pair_cutoff() * pair_cutoff();
    const auto& list = md::PairLoop::covering_list(ctx, rc2, "morse/smooth/linear");
    const auto view = special_.rows(f, list);
    const Kernel kernel{table_.data(), width_, types, rc2, view.scales};
    if (view.direct)
    {
        loop_.run(ctx, view.rows, internal::SpecialPairRows::Direct{kernel, special_.topology(f)}).flush_to(ctx);
    }
    else
    {
        loop_.run(ctx, view.rows, kernel).flush_to(ctx);
    }
}
} // namespace ATV::cpu
