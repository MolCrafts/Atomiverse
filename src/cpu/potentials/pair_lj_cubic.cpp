#include "atomiverse/cpu/potentials/pair_lj_cubic.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/lj_type_table.h"
#include "atomiverse/core/pair_kernel.h"

namespace ATV::cpu
{
namespace
{
// Holian and Ravelo, Phys. Rev. B 51, 11275 (1995). The LJ inflection
// point has (sigma / rs)^6 = 7/26. Matching the slope of the cubic with
// a double root at rc and U''(rs) = 0 gives rc - rs = 19 rs / 48.
constexpr double kJoin = 1.244455060259808; // (26/7)^(1/6)
constexpr double kCutoff = kJoin * (67.0 / 48);

class CubicTable final : public LJTypeTable
{
  public:
    CubicTable(std::vector<LJTypeCoeff> rows, double reach) : LJTypeTable(std::move(rows), reach)
    {
        resolve(
            named_types(), false,
            [](const LJPairCoeff& a, const LJPairCoeff& b, LJPairCoeff& pair) {
                pair.epsilon = std::sqrt(a.epsilon) * std::sqrt(b.epsilon);
                pair.sigma = std::sqrt(a.sigma * b.sigma);
                pair.cut_lj = std::sqrt(a.cut_lj * b.cut_lj);
            },
            [](LJPairCoeff&, bool) {});
    }
};
} // namespace

PairLJCubic::PairLJCubic(double epsilon, double sigma, std::array<double, 3> special)
    : PairLJCubic({{0, 0, epsilon, sigma}}, special)
{
    width_ = 0;
}

PairLJCubic::PairLJCubic(std::vector<LJTypeCoeff> coeffs, std::array<double, 3> special)
    : PairPotential(0), weights_(special), coeffs_(coeffs)
{
    for (double weight : special)
    {
        if (!(weight >= 0 && weight <= 1))
            throw std::invalid_argument("lj/cubic requires special weights in [0,1]");
    }
    double reach = 0;
    int first = 1;
    int last = 0;
    std::vector<bool> diagonal(coeffs.size() + 1);
    for (auto& row : coeffs)
    {
        if (row.cutoff)
            throw std::invalid_argument("lj/cubic derives its cutoff from sigma. Leave row cutoffs unset");
        const auto [lo, hi] = std::minmax(row.type_i, row.type_j);
        if (lo < 0 || static_cast<std::size_t>(hi) > coeffs.size())
            throw std::invalid_argument("lj/cubic requires a diagonal for every type from zero or one");
        first = std::min(first, lo);
        last = std::max(last, hi);
        if (lo == hi)
            diagonal[lo] = true;
        row.cutoff = kCutoff * row.sigma;
        reach = std::max(reach, *row.cutoff);
    }
    // Check coverage before resolving the square table. Keep duplicate rows
    // in input order so the last well for each pair still wins.
    for (std::size_t i = first; i <= static_cast<std::size_t>(last); ++i)
    {
        if (!diagonal[i])
            throw std::invalid_argument("lj/cubic requires a diagonal for every type");
    }
    const CubicTable resolved(std::move(coeffs), reach);
    width_ = resolved.n_types();
    table_.reserve(resolved.pairs().size());
    for (const auto& p : resolved.pairs())
    {
        if (p.cut_lj == 0)
        {
            table_.emplace_back();
            continue;
        }
        const double join = kJoin * p.sigma;
        const double inv = 1 / (p.cut_lj - join);
        const double scale = (-133.0 / 338) * p.epsilon;
        // An inactive pair has an empty interaction interval, even at coincidence.
        const Entry e{p.epsilon, p.sigma * p.sigma, join * join, p.epsilon == 0 ? 0 : p.cut_ljsq, p.cut_lj, inv,
                      scale,     3 * scale * inv};
        if (!std::isnormal(e.sigma2) || !std::isnormal(p.cut_ljsq) || !std::isnormal(inv) ||
            !std::isfinite(24 * p.epsilon) ||
            (p.epsilon > 0 && (!std::isnormal(scale) || !std::isnormal(e.force_scale))))
            throw std::invalid_argument("lj/cubic cannot represent derived coefficients");
        table_.push_back(e);
        set_pair_cutoff_(std::max(pair_cutoff(), e.cutoff));
    }
}

std::span<const GhostField> PairLJCubic::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_type, "PairLJCubic")};
    if (width_)
        return fields;
    return {};
}

void PairLJCubic::build(const BuildContext& ctx)
{
    loop_.build(ctx);
    special_.build(ctx.frame, weights_[0], weights_[1], weights_[2]);
}

void PairLJCubic::compute(const LaunchContext& ctx)
{
    const auto& f = ctx.frame;
    const int* types = nullptr;
    if (width_)
    {
        if (!f.has("atoms", kAtom_type.key))
            throw std::invalid_argument("lj/cubic requires atoms.type_id for typed coefficients");
        types = f.span(kAtom_type).data();
        // Coverage is contiguous. Check local and ghost IDs without gathering
        // the diagonal coefficients again on every force evaluation.
        const int first = table_.front().cutoff == 0 ? 1 : 0;
        const int end = static_cast<int>(width_);
        unsigned invalid = 0;
        for (int i = 0; i < f.n_total(); ++i)
            invalid |= static_cast<unsigned>(types[i] < first || types[i] >= end);
        if (invalid != 0)
            throw std::invalid_argument("lj/cubic needs a diagonal for every atoms.type_id");
    }
    const double rc2 = pair_cutoff() * pair_cutoff();
    const auto& list = md::PairLoop::covering_list(ctx, rc2, "lj/cubic");
    const auto view = special_.rows(f, list);
    struct Kernel
    {
        const Entry* table;
        std::size_t width;
        const int* type;
        double outer;
        const double* scales;
        [[nodiscard]] double cutoff_sq() const { return outer; }
        [[nodiscard]] const Entry* row(int i) const { return type ? table + width * type[i] : table; }
        [[nodiscard]] bool singular_at_zero(int i, int j) const { return row(i)[type ? type[j] : 0].epsilon != 0; }
        md::PairTerm term(const Entry* ri, int j, double weight, double r2) const
        {
            const auto& e = ri[type ? type[j] : 0];
            if (r2 >= e.cutoff2)
                return {};
            if (r2 <= e.join2)
            {
                const auto lj = potentials::LJKernel{e.epsilon, e.sigma2, e.join2, 0}.raw(r2, 0., 0.);
                return {weight * lj.fpair, weight * lj.energy};
            }
            // x runs from one to zero. Factoring out x² preserves the
            // quadratic zero near rc. Differentiate x²(3-x) for -U'/r.
            const double r = std::sqrt(r2);
            const double x = (e.cutoff - r) * e.inv_width;
            const double wx = weight * x;
            return {e.force_scale * wx * (2 - x) / r, e.energy_scale * wx * x * (3 - x)};
        }
        md::PairTerm operator()(const Entry* ri, const md::PairSite& p, const md::PairChunk& /*unused*/) const
        {
            return term(ri, p.j, scales ? scales[p.entry] : 1, p.r2);
        }
    };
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
