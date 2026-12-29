/// @brief Short-range Gaussian pair law with mixing in width space.
#include "atomiverse/cpu/potentials/pair_gauss.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu
{
namespace
{
struct Well
{
    double amplitude, decay, cutoff;
};

Well mixed(const Well& x, const Well& y, const std::string& mix)
{
    // Width s = 1/sqrt(2B). Ratios keep the sixth powers bounded, even
    // when the two decay constants are many orders of magnitude apart.
    const auto distance = [&](long double a, long double b) {
        if (mix == "geometric")
            return std::sqrt(a) * std::sqrt(b);
        if (mix == "arithmetic")
            return std::midpoint(a, b);
        const auto [lo, hi] = std::minmax(a, b);
        return hi * std::pow((1 + std::pow(lo / hi, 6)) / 2, 1.L / 6);
    };
    const long double sx = 1 / std::sqrt(2.L * x.decay);
    const long double sy = 1 / std::sqrt(2.L * y.decay);
    const auto s = distance(sx, sy);
    long double a = std::sqrt(std::abs(static_cast<long double>(x.amplitude))) *
                    std::sqrt(std::abs(static_cast<long double>(y.amplitude)));
    if (mix == "sixthpower")
    {
        const auto ratio = std::min(sx, sy) / std::max(sx, sy);
        a = a * ratio * ratio * (2 * ratio / (1 + std::pow(ratio, 6)));
    }
    if (x.amplitude < 0 || y.amplitude < 0)
        a = -a;
    if (x.amplitude != 0 && y.amplitude != 0 && static_cast<double>(a) == 0)
        throw std::invalid_argument("gauss mixed amplitude underflows");
    return {static_cast<double>(a), static_cast<double>(0.5L / s / s),
            static_cast<double>(distance(x.cutoff, y.cutoff))};
}
} // namespace

PairGauss::PairGauss(double amplitude, double B, double cutoff, bool shift, std::array<double, 3> special)
    : PairGauss({{{0, 0}, {amplitude, B}}}, cutoff, "geometric", shift, special)
{
    width_ = 0;
}

PairGauss::PairGauss(const Coeffs& coeffs, double cutoff, const std::string& mix, bool shift,
                     std::array<double, 3> special)
    : PairPotential(0), weights_(special), default_cutoff_(cutoff), mix_(mix), shift_(shift)
{
    if (coeffs.empty() || !(cutoff > 0 && std::isfinite(cutoff)))
        throw std::invalid_argument("gauss requires coefficients and a positive finite cutoff");
    if (mix != "geometric" && mix != "arithmetic" && mix != "sixthpower")
        throw std::invalid_argument("gauss mix must be geometric, arithmetic or sixthpower");
    for (double w : special)
    {
        if (!(w >= 0 && w <= 1))
            throw std::invalid_argument("gauss requires special weights in [0,1]");
    }
    const auto well = [cutoff](const auto& v) { return Well{v[0], v[1], v.size() == 3 ? v[2] : cutoff}; };
    for (const auto& [key, v] : coeffs)
    {
        const auto [i, j] = key;
        if (i < 0 || j < 0 || !coeffs_.emplace(std::minmax(i, j), v).second)
            throw std::invalid_argument("gauss requires unique unordered nonnegative type pairs");
        if ((v.size() != 2 && v.size() != 3) || !std::isfinite(v[0]) || !(v[1] > 0 && std::isfinite(v[1])) ||
            (v.size() == 3 && !(v[2] > 0 && std::isfinite(v[2]))))
            throw std::invalid_argument("gauss needs finite A, positive finite B and optional positive finite cutoff");
        width_ = std::max(width_, static_cast<std::size_t>(std::max(i, j)) + 1);
    }
    for (std::size_t i = 0; i < width_; ++i)
    {
        if (!coeffs_.contains({i, i}))
            throw std::invalid_argument("gauss needs a diagonal for every type starting at 0");
    }

    entries_.resize(width_ * width_);
    for (std::size_t i = 0; i < width_; ++i)
    {
        const auto x = well(coeffs_.at({i, i}));
        for (std::size_t j = i; j < width_; ++j)
        {
            const auto it = coeffs_.find({i, j});
            const auto [a, b, rc] = it == coeffs_.end() ? mixed(x, well(coeffs_.at({j, j})), mix) : well(it->second);
            const double rc2 = rc * rc;
            const auto force = static_cast<double>(-2.L * a * b);
            if (!(b > 0 && rc2 > 0 && std::isfinite(rc2) && std::isfinite(force)) || (a != 0 && force == 0))
                throw std::invalid_argument("gauss squared cutoff or force coefficient out of range");
            entries_[i * width_ + j] =
                entries_[j * width_ + i] = {rc2, b, a, force, shift ? a * std::exp(-b * rc2) : 0};
            set_pair_cutoff_(std::max(pair_cutoff(), rc));
        }
    }
}

std::span<const GhostField> PairGauss::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_type, "PairGauss")};
    if (width_)
        return fields;
    return {};
}

void PairGauss::build(const BuildContext& ctx)
{
    loop_.build(ctx);
    special_.build(ctx.frame, weights_[0], weights_[1], weights_[2]);
}

void PairGauss::compute(const LaunchContext& ctx)
{
    const auto& f = ctx.frame;
    const int* types = nullptr;
    if (width_)
    {
        if (!f.has("atoms", kAtom_type.key))
            throw std::invalid_argument("gauss requires atoms.type_id for typed coefficients");
        types = f.span(kAtom_type).data();
        for (int i = 0; i < f.n_total(); ++i)
        {
            if (static_cast<std::size_t>(types[i]) >= width_)
                throw std::invalid_argument("gauss needs coefficients for every atoms.type_id");
        }
    }
    const double rc2 = pair_cutoff() * pair_cutoff();
    const auto& list = md::PairLoop::covering_list(ctx, rc2, "gauss");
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
        [[nodiscard]] static bool singular_at_zero(int /*unused*/, int /*unused*/) { return false; }
        const Entry& coeff(const Entry* ri, int j) const { return ri[type ? type[j] : 0]; }
        void prepare(const Entry* ri, const double* r2, const int* j, int count, md::PairChunk& chunk) const
        {
            using Batch = xsimd::batch<double>;
            constexpr int lanes = static_cast<int>(Batch::size);
            for (int k = 0; k < count; ++k)
                chunk.a[k] = -coeff(ri, j[k]).decay * r2[k];
            for (int k = count; k % lanes != 0; ++k)
                chunk.a[k] = 0;
            for (int k = 0; k < count; k += lanes)
                xsimd::exp(Batch::load_aligned(chunk.a + k)).store_aligned(chunk.a + k);
        }
        md::PairTerm term(const Entry* ri, int j, double w, double r2,
                          std::optional<double> prepared = std::nullopt) const
        {
            const auto& e = coeff(ri, j);
            if (r2 >= e.rc2 || e.amplitude == 0)
                return {};
            // Direct special pairs have no batch. A batch may flush a subnormal
            // exponential to zero even when multiplication by A makes it significant.
            const double g = prepared && *prepared != 0 ? *prepared : std::exp(-e.decay * r2);
            return {w * e.force * g, w * (e.offset - e.amplitude * g)};
        }
        md::PairTerm operator()(const Entry* ri, const md::PairSite& p, const md::PairChunk& chunk) const
        {
            return term(ri, p.j, scales ? scales[p.entry] : 1, p.r2, chunk.a[p.k]);
        }
    };
    const Kernel kernel{entries_.data(), width_, types, rc2, view.scales};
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
