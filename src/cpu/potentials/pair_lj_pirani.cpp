/// @brief Pirani et al., Phys. Chem. Chem. Phys. 10, 5489–5503 (2008).
#include "atomiverse/cpu/potentials/pair_lj_pirani.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu
{
struct PairLJPirani::Kernel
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
    [[nodiscard]] bool singular_at_zero(int i, int j) const { return row(i)[type ? type[j] : 0].epsilon != 0; }

    // H = (A-B)/(n-g), K = -dH/dn. Differentiating U/epsilon = g H - B
    // in log r includes dn/dlog r = 2 alpha q even when n crosses g.
    static std::pair<B, B> radial(B r2, B alpha, B beta, B g, B inv_rm2, B epsilon, B offset)
    {
        const B q = r2 * inv_rm2;
        const B slope = alpha * q;
        const B n = beta + slope;
        const B d = n - g;
        const B l = -0.5 * xsimd::log(q);
        const B a = xsimd::exp(n * l);
        const B b = xsimd::exp(g * l);
        const B z = d * l;
        const auto close = xsimd::abs(z) < 0.001;
        const B inv = 1.0 / xsimd::select(close, B(1.), d);
        B h = (a - b) * inv;
        B k = (h - l * a) * inv;
        if (xsimd::any(close))
        {
            // expm1(z)/z and its derivative through fourth order.
            const B t = xsimd::select(close, z, B(0.));
            const B ratio = 1. + t * (0.5 + t * (1. / 6 + t * (1. / 24 + t / 120.)));
            const B deriv = 0.5 + t * (1. / 3 + t * (1. / 8 + t * (1. / 30 + t / 144.)));
            h = xsimd::select(close, b * l * ratio, h);
            k = xsimd::select(close, -b * l * l * deriv, k);
        }
        return {epsilon * g * (n * h + 2. * slope * k) / r2, epsilon * (g * h - b) - offset};
    }

    // Cutoff shifts and uncached special rows use the same law as the batched walk.
    static md::PairTerm single(const Entry& e, double r2, double weight)
    {
        const auto [f, u] = radial(B(r2), B(e.alpha), B(e.beta), B(e.gamma), B(e.inv_rm2), B(e.epsilon), B(e.offset));
        return {weight * f.get(0), weight * u.get(0)};
    }

    md::PairTerm term(const Entry* ri, int j, double weight, double r2) const
    {
        const auto& e = ri[type ? type[j] : 0];
        if (r2 >= e.rc2 || e.epsilon == 0)
            return {};
        return single(e, r2, weight);
    }

    void prepare(const Entry* ri, const double* r2, const int* js, int count, md::PairChunk& chunk) const
    {
        if (!type)
        {
            if (ri->epsilon == 0)
            {
                std::fill_n(chunk.a, count, 0.);
                std::fill_n(chunk.b, count, 0.);
                return;
            }
            for (int k = 0; k < count; k += lanes)
            {
                B s = B::load_unaligned(r2 + k);
                if (k + lanes > count)
                {
                    // Repeat an active separation in unused lanes.
                    alignas(B) double tail[lanes];
                    std::copy_n(r2 + k, count - k, tail);
                    std::fill(tail + (count - k), tail + lanes, r2[k]);
                    s = B::load_aligned(tail);
                }
                const auto [f, u] =
                    radial(s, B(ri->alpha), B(ri->beta), B(ri->gamma), B(ri->inv_rm2), B(ri->epsilon), B(ri->offset));
                f.store_aligned(chunk.a + k);
                u.store_aligned(chunk.b + k);
            }
            return;
        }

        for (int k = 0; k < count; k += lanes)
        {
            // Repeat the last pair for padding. Gather without branching on individual cutoffs.
            alignas(B) double alpha[lanes];
            alignas(B) double beta[lanes];
            alignas(B) double gamma[lanes];
            alignas(B) double inv_rm2[lanes];
            alignas(B) double epsilon[lanes];
            alignas(B) double offset[lanes];
            alignas(B) double rc2[lanes];
            alignas(B) double s[lanes];
            for (int lane = 0; lane < lanes; ++lane)
            {
                const int p = std::min(k + lane, count - 1);
                const auto& e = ri[type[js[p]]];
                alpha[lane] = e.alpha;
                beta[lane] = e.beta;
                gamma[lane] = e.gamma;
                inv_rm2[lane] = e.inv_rm2;
                epsilon[lane] = e.epsilon;
                offset[lane] = e.offset;
                rc2[lane] = e.rc2;
                s[lane] = r2[p];
            }
            const B distance_sq = B::load_aligned(s);
            const B depth = B::load_aligned(epsilon);
            const auto active = (!(distance_sq >= B::load_aligned(rc2))) & (depth != B(0.));
            // An inactive lane has zero depth and shift. Choose q = 2, n = 1, g = 0
            // so it cannot trigger the near-equality series for the whole batch.
            const auto [f, u] =
                radial(xsimd::select(active, distance_sq, B(2.)), xsimd::select(active, B::load_aligned(alpha), B(0.)),
                       xsimd::select(active, B::load_aligned(beta), B(1.)),
                       xsimd::select(active, B::load_aligned(gamma), B(0.)),
                       xsimd::select(active, B::load_aligned(inv_rm2), B(1.)), xsimd::select(active, depth, B(0.)),
                       xsimd::select(active, B::load_aligned(offset), B(0.)));
            f.store_aligned(chunk.a + k);
            u.store_aligned(chunk.b + k);
        }
    }

    md::PairTerm operator()(const Entry* /*unused*/, const md::PairSite& p, const md::PairChunk& chunk) const
    {
        const double w = scales ? scales[p.entry] : 1;
        return {w * chunk.a[p.k], w * chunk.b[p.k]};
    }
};

PairLJPirani::PairLJPirani(double alpha, double beta, double gamma, double rm, double epsilon, double cutoff,
                           bool shift, std::array<double, 3> special)
    : PairLJPirani({{{0, 0}, {alpha, beta, gamma, rm, epsilon}}}, cutoff, shift, special)
{
    width_ = 0;
}

PairLJPirani::PairLJPirani(const std::map<std::pair<int, int>, std::vector<double>>& coeffs, double cutoff, bool shift,
                           std::array<double, 3> special)
    : PairPotential(0), weights_(special), coeffs_(coeffs), shift_(shift)
{
    if (!(cutoff > 0 && std::isnormal(cutoff * cutoff)) || coeffs.empty())
        throw std::invalid_argument("lj/pirani needs coefficients and a positive finite cutoff");
    for (double w : special)
    {
        if (!(w >= 0 && w <= 1))
            throw std::invalid_argument("lj/pirani requires special weights in [0,1]");
    }
    for (const auto& [key, v] : coeffs)
    {
        const auto [i, j] = key;
        if (i < 0 || j < 0 || (i != j && coeffs.contains({j, i})))
            throw std::invalid_argument("lj/pirani requires unique unordered nonnegative type pairs");
        width_ = std::max(width_, static_cast<std::size_t>(std::max(i, j)) + 1);
        if ((v.size() != 5 && v.size() != 6) || !(v[2] > 0 && v[3] > 0 && v[4] >= 0) ||
            (v.size() == 6 && !(v[5] > 0)) || !std::ranges::all_of(v, [](double x) { return std::isfinite(x); }))
        {
            throw std::invalid_argument(
                "lj/pirani needs finite alpha, beta, gamma > 0, rm > 0, epsilon >= 0 and optional cutoff > 0");
        }
    }
    if (coeffs.size() != width_ * (width_ + 1) / 2)
        throw std::invalid_argument("lj/pirani requires every type pair from zero, including cross coefficients");
    table_.resize(width_ * width_);
    double largest = 0;
    for (auto& [key, v] : coeffs_)
    {
        const auto [i, j] = key;
        if (v.size() == 5)
            v.push_back(cutoff);
        const double rc = v[5];
        Entry e{v[0], v[1], v[2], 1 / (v[3] * v[3]), v[4], rc * rc, 0};
        const double q = e.rc2 * e.inv_rm2;
        if (!std::isnormal(e.rc2) || !std::isnormal(e.inv_rm2) || !std::isnormal(q) ||
            !std::isfinite(e.beta + e.alpha * q) || !std::isfinite(2 * (e.alpha * q)) ||
            !std::isfinite(e.gamma * e.epsilon))
            throw std::invalid_argument("lj/pirani cannot represent derived coefficients");
        if (shift_ && e.epsilon > 0)
        {
            e.offset = Kernel::single(e, e.rc2, 1).energy;
            if (!std::isfinite(e.offset))
                throw std::invalid_argument("lj/pirani cannot represent the cutoff shift");
        }
        table_[i * width_ + j] = table_[j * width_ + i] = e;
        largest = std::max(largest, rc);
    }
    set_pair_cutoff_(largest);
}

std::span<const GhostField> PairLJPirani::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_type, "PairLJPirani")};
    if (width_)
        return fields;
    return {};
}

void PairLJPirani::build(const BuildContext& ctx)
{
    loop_.build(ctx);
    special_.build(ctx.frame, weights_[0], weights_[1], weights_[2]);
}

void PairLJPirani::compute(const LaunchContext& ctx)
{
    const auto& f = ctx.frame;
    const int* types = nullptr;
    if (width_)
    {
        if (!f.has("atoms", kAtom_type.key))
            throw std::invalid_argument("lj/pirani requires atoms.type_id for typed coefficients");
        types = f.span(kAtom_type).data();
        for (int i = 0; i < f.n_total(); ++i)
        {
            if (static_cast<std::size_t>(types[i]) >= width_)
                throw std::invalid_argument("lj/pirani needs coefficients for every atoms.type_id");
        }
    }
    const double rc2 = pair_cutoff() * pair_cutoff();
    const auto& list = md::PairLoop::covering_list(ctx, rc2, "lj/pirani");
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
