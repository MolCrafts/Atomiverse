/// @brief SDK/SPICA coarse-grained Lennard-Jones pair.
#include "atomiverse/cpu/potentials/pair_sdk.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu
{

PairSDK::PairSDK(double epsilon, double sigma, double cutoff, bool shift, std::array<double, 3> special)
    : PairSDK({{{0, 0}, {epsilon, sigma}}}, cutoff, shift, special)
{
    width_ = 0;
}

PairSDK::PairSDK(const std::map<std::pair<int, int>, std::vector<double>>& coeffs, double cutoff, bool shift,
                 std::array<double, 3> special)
    : weights_(special)
{
    if (!(cutoff > 0 && std::isfinite(cutoff)) || coeffs.empty())
        throw std::invalid_argument("lj/spica requires a positive finite cutoff and coefficients");
    for (double w : special)
    {
        if (!(w >= 0 && w <= 1))
            throw std::invalid_argument("lj/spica requires special weights in [0,1]");
    }
    for (const auto& [key, v] : coeffs)
    {
        auto [i, j] = key;
        if (i < 0 || j < 0 || (i != j && coeffs.contains({j, i})))
            throw std::invalid_argument("lj/spica requires unique unordered nonnegative type pairs");
        width_ = std::max(width_, static_cast<std::size_t>(std::max(i, j)) + 1);

        if ((v.size() != 2 && v.size() != 3) || !(v[0] >= 0 && v[1] > 0) || (v.size() == 3 && !(v[2] > 0)) ||
            !std::ranges::all_of(v, [](double x) { return std::isfinite(x); }))
        {
            throw std::invalid_argument("lj/spica needs finite epsilon >= 0, "
                                        "sigma > 0 and optional cutoff > 0");
        }
    }
    // Unique unordered keys fill the triangle exactly iff every pair is present.
    if (coeffs.size() != width_ * (width_ + 1) / 2)
    {
        throw std::invalid_argument("lj/spica requires every type pair from "
                                    "zero, including cross coefficients");
    }
    table_.resize(width_ * width_);
    for (const auto& [key, v] : coeffs)
    {
        const auto [i, j] = key;
        const double rc = v.size() == 3 ? v[2] : cutoff;
        const double a = 6.75 * v[0] * std::pow(v[1], 9);
        const double b = 6.75 * v[0] * std::pow(v[1], 6);
        Entry e{rc * rc, a, b, 9 * a, 6 * b, 0};
        if (shift && v[0] > 0)
        {
            const double inv = 1 / rc;
            e.offset = e.radial(inv * inv, inv * inv * inv, 1).energy;
        }
        if (!std::isnormal(e.rc2) || !std::isfinite(e.offset) || !std::isfinite(e.na) || !std::isfinite(e.mb) ||
            (v[0] > 0 && (!std::isnormal(a) || !std::isnormal(b))))
            throw std::invalid_argument("lj/spica cannot represent derived coefficients");
        table_[i * width_ + j] = table_[j * width_ + i] = e;
        cutoff_ = std::max(cutoff_, rc);
    }
}
std::span<const GhostField> PairSDK::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_type, "PairSDK")};
    if (width_)
        return fields;
    return {};
}

void PairSDK::build(const BuildContext& ctx)
{
    loop_.reset();
    special_.build(ctx.frame, weights_[0], weights_[1], weights_[2]);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one hot loop over the pair rows
void PairSDK::launch(const LaunchContext& ctx)
{
    const auto& f = ctx.frame;
    const int* types = nullptr;
    if (width_)
    {
        if (!f.has("atoms", kAtom_type.key))
            throw std::invalid_argument("lj/spica requires atoms.type_id for typed coefficients");
        types = f.span(kAtom_type).data();
        for (int i = 0; i < f.n_total(); ++i)
        {
            if (static_cast<std::size_t>(types[i]) >= width_)
                throw std::invalid_argument("lj/spica needs coefficients for every atoms.type_id");
        }
    }
    const double rc2 = cutoff_ * cutoff_;
    const auto* list = md::PairLoop::covering_list(ctx, rc2);
    if (!list)
        throw std::runtime_error("lj/spica requires a NeighborList covering every pair cutoff");
    const auto view = special_.rows(f, *list);
    struct Kernel
    {
        const Entry* table;
        std::size_t width;
        const int* type;
        double outer;
        const double* scales;
        [[nodiscard]] double cutoff_sq() const { return outer; }
        [[nodiscard]] const Entry* row(int i) const { return type ? table + width * type[i] : table; }
        const Entry& coeff(const Entry* row, int j) const { return row[type ? type[j] : 0]; }
        [[nodiscard]] bool singular_at_zero(int i, int j) const { return coeff(row(i), j).a != 0; }
        void prepare(const Entry* /*unused*/, const double* r2, int count, md::PairChunk& c) const
        {
            using B = xsimd::batch<double>;
            for (int k = 0; k < count; k += B::size)
            {
                const B q = B(1.) / B::load_unaligned(r2 + k);
                q.store_aligned(c.a + k);
                (q * xsimd::sqrt(q)).store_aligned(c.b + k);
            }
        }
        md::PairTerm operator()(const Entry* row, const md::PairSite& p, const md::PairChunk& c) const
        {
            const auto& e = coeff(row, p.j);
            if (p.r2 >= e.rc2 || e.a == 0)
                return {};
            return e.radial(c.a[p.k], c.b[p.k], scales ? scales[p.entry] : 1);
        }
        md::PairTerm term(const Entry* row, int j, double w, double r2) const
        {
            const auto& e = coeff(row, j);
            if (r2 >= e.rc2 || e.a == 0)
                return {};
            const double q = 1 / r2;
            return e.radial(q, q * std::sqrt(q), w);
        }
    };
    const Kernel kernel{table_.data(), width_, types, rc2, view.scales};
    if (view.direct)
    {
        loop_.run(ctx, view.rows, internal::SpecialPairRows::Direct{kernel, special_.topology(f)}).flush_to(ctx);
    }
    else if (ctx.stress_requested || !ctx.forces_requested || view.scales)
    {
        loop_.run(ctx, view.rows, kernel).flush_to(ctx);
    }
    else
    {
        // Fuse the ordinary MD half-list walk. Avoid compacting displacements
        // and rereading the survivor indices when no virial is requested.
        std::atomic<bool> singular{false};
        auto run = [&]<bool Uniform> {
            struct ForceWalk : Kernel
            {
                const StorageReal *x, *y, *z;
                std::atomic<bool>* singular;
                void walk(const md::PairRows& rows, int begin, int end, md::ForceRows forces, md::PairAcc& acc,
                          bool /*unused*/, bool /*unused*/) const
                {
                    double* __restrict fx = forces.fx;
                    double* __restrict fy = forces.fy;
                    double* __restrict fz = forces.fz;
                    double energy = 0;
                    for (int ii = begin; ii < end; ++ii)
                    {
                        const int i = rows.ilist[ii];
                        const auto* ri = row(i);
                        const double xi = x[i];
                        const double yi = y[i];
                        const double zi = z[i];
                        const int off = rows.firstneigh[i];
                        const int last = off + rows.numneigh[i];
                        int k = off;
                        // Uniform coefficients broadcast across the half row.
                        // Keep scatter and energy in neighbor order. Reduce the
                        // central force once per row (1e-9 absolute in the
                        // force-request test, 1e-8 relative on the liquid).
                        using B = xsimd::batch<double>;
                        constexpr int lanes = B::size;
                        double ax = 0;
                        double ay = 0;
                        double az = 0;
                        if constexpr (Uniform)
                        {
                            if (ri->a == 0)
                                continue;
                            B sx(0.);
                            B sy(0.);
                            B sz(0.);
                            for (; last - k >= lanes; k += lanes)
                            {
                                alignas(B) double u[lanes];
                                alignas(B) double v[lanes];
                                alignas(B) double w[lanes];
                                alignas(B) double en[lanes];
                                // Reuse one index batch across the three Frame
                                // columns. Scatter remains ordered for repeated
                                // destinations (including periodic images).
                                using Indices = xsimd::batch<std::int64_t>;
                                const auto ids = Indices::load_unaligned(rows.neighbors + k);
                                const B dx = B(xi) - B::gather(x, ids);
                                const B dy = B(yi) - B::gather(y, ids);
                                const B dz = B(zi) - B::gather(z, ids);
                                const B r2 = dx * dx + dy * dy + dz * dz;
                                // Leave exceptional batches to the scalar checks.
                                if (xsimd::any(r2 == B(0.)))
                                    break;
                                const auto active = r2 < B(ri->rc2);
                                const B q = B(1.) / r2;
                                const B t = q * xsimd::sqrt(q);
                                const B s = t * t;
                                const B factor = xsimd::select(active, q * s * (B(ri->na) * t - B(ri->mb)), B(0.));
                                xsimd::select(active, s * (B(ri->a) * t - B(ri->b)) - B(ri->offset), B(0.))
                                    .store_unaligned(en);
                                sx += dx * factor;
                                sy += dy * factor;
                                sz += dz * factor;
                                (dx * factor).store_unaligned(u);
                                (dy * factor).store_unaligned(v);
                                (dz * factor).store_unaligned(w);
                                // Visit only interacting lanes, in row order.
                                for (auto bits = active.mask(); bits; bits &= bits - 1)
                                {
                                    const int l = std::countr_zero(bits);
                                    const int j = rows.neighbors[k + l];
                                    fx[j] -= u[l];
                                    fy[j] -= v[l];
                                    fz[j] -= w[l];
                                    energy += en[l];
                                }
                            }
                            ax = xsimd::reduce_add(sx);
                            ay = xsimd::reduce_add(sy);
                            az = xsimd::reduce_add(sz);
                        }
                        for (; k < last; ++k)
                        {
                            const int j = rows.neighbors[k];
                            const double dx = xi - x[j];
                            const double dy = yi - y[j];
                            const double dz = zi - z[j];
                            const double r2 = dx * dx + dy * dy + dz * dz;
                            const auto& e = coeff(ri, j);
                            if (r2 >= e.rc2 || e.a == 0)
                                continue;
                            if (r2 == 0)
                            {
                                if (i != j)
                                    singular->store(true, std::memory_order_relaxed);
                                continue;
                            }
                            const double q = 1 / r2;
                            const auto value = e.radial(q, q * std::sqrt(q), 1);
                            const double u = dx * value.fpair;
                            const double v = dy * value.fpair;
                            const double w = dz * value.fpair;
                            ax += u;
                            ay += v;
                            az += w;
                            fx[j] -= u;
                            fy[j] -= v;
                            fz[j] -= w;
                            energy += value.energy;
                        }
                        fx[i] += ax;
                        fy[i] += ay;
                        fz[i] += az;
                    }
                    acc.energy = energy;
                }
            };
            const ForceWalk walk{kernel, f.span(kAtom_x).data(), f.span(kAtom_y).data(), f.span(kAtom_z).data(),
                                 &singular};
            return loop_.run(ctx, view.rows, walk);
        };
        const auto totals = types ? run.operator()<false>() : run.operator()<true>();
        if (singular.load(std::memory_order_relaxed))
            throw std::runtime_error("singular pair interaction at coincident sites");
        totals.flush_to(ctx);
    }
}
} // namespace ATV::cpu
