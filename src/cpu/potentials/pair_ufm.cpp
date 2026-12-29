/// @brief Scaled Uhlenbeck–Ford model, Paula Leite et al., Phys. Rev. E 96, 032115 (2017).
#include "atomiverse/cpu/potentials/pair_ufm.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace ATV::cpu
{
// With x = r²/σ² and q = exp(−x), −2 dU/d(r²) = (2ε/σ²) q/(1−q).
// Evaluate the smaller of q and 1−q directly, including at the shift radius.
md::PairTerm PairUhlenbeckFord::Entry::radial(double r2, double weight) const
{
    const double x = r2 * inv_sigma2;
    if (x <= std::numbers::ln2)
    {
        // When the product underflows, corrections to the x → 0 limit
        // are smaller than one ulp. Keep the separate logarithms finite.
        if (x < std::numeric_limits<double>::min())
            return {2 * (weight * epsilon / r2), weight * (-epsilon * (std::log(r2) + std::log(inv_sigma2)) - offset)};
        const double h = -std::expm1(-x);
        return {weight * prefactor * (1 - h) / h, weight * (-epsilon * std::log(h) - offset)};
    }
    const double q = std::exp(-x);
    return {weight * prefactor * q / (1 - q), weight * (-epsilon * std::log1p(-q) - offset)};
}

PairUhlenbeckFord::PairUhlenbeckFord(double epsilon, double sigma, double cutoff, bool shift,
                                     std::array<double, 3> special)
    : PairUhlenbeckFord({{{0, 0}, {epsilon, sigma}}}, cutoff, shift, special)
{
    width_ = 0;
}

PairUhlenbeckFord::PairUhlenbeckFord(const Coeffs& coeffs, double cutoff, bool shift, std::array<double, 3> special)
    : PairPotential(0), default_cutoff_(cutoff), shift_(shift), weights_(special)
{
    if (!(cutoff > 0 && std::isfinite(cutoff)) || coeffs.empty())
        throw std::invalid_argument("ufm needs coefficients and a positive finite cutoff");
    for (double w : special)
    {
        if (!(w >= 0 && w <= 1))
            throw std::invalid_argument("ufm special weights must be in [0,1]");
    }

    const auto radius = [cutoff](const auto& row) { return row.size() == 3 ? row[2] : cutoff; };
    for (const auto& [key, v] : coeffs)
    {
        const auto [i, j] = std::minmax(key.first, key.second);
        if (i < 0 || !coeffs_.emplace(std::pair{i, j}, v).second)
            throw std::invalid_argument("ufm requires unique unordered nonnegative type pairs");
        if ((v.size() != 2 && v.size() != 3) || !(v[0] >= 0 && v[1] > 0 && radius(v) > 0) ||
            !std::ranges::all_of(v, [](double x) { return std::isfinite(x); }))
        {
            throw std::invalid_argument("ufm expects finite epsilon >= 0, sigma > 0 and optional cutoff > 0");
        }
        width_ = std::max(width_, static_cast<std::size_t>(j) + 1);
        set_pair_cutoff_(std::max(pair_cutoff(), radius(v)));
    }
    for (std::size_t i = 0; i < width_; ++i)
    {
        if (!coeffs_.contains({i, i}))
            throw std::invalid_argument("ufm needs a diagonal for every type starting at zero");
    }

    const auto geometric = [](double x, double y) {
        if (x == y)
            return x;
        // Round once for exact mixed cutoffs. Split the roots only for extreme products.
        const double product = x * y;
        return std::isnormal(product) ? std::sqrt(product) : std::sqrt(x) * std::sqrt(y);
    };
    table_.resize(width_ * width_);
    for (std::size_t i = 0; i < width_; ++i)
    {
        const auto& x = coeffs_.at({i, i});
        for (std::size_t j = i; j < width_; ++j)
        {
            const auto& y = coeffs_.at({j, j});
            const auto it = coeffs_.find({i, j});
            const bool mix = it == coeffs_.end();
            const double eps = mix ? geometric(x[0], y[0]) : it->second[0];
            const double sigma = mix ? geometric(x[1], y[1]) : it->second[1];
            const double rc = mix ? geometric(radius(x), radius(y)) : radius(it->second);
            const double a = 1 / (sigma * sigma);
            Entry e{rc * rc, a, 2 * (a * eps), eps, 0};
            if (!(e.rc2 > 0 && std::isfinite(e.rc2) && a > 0 && std::isfinite(a) && std::isfinite(e.prefactor) &&
                  (eps == 0 || e.prefactor > 0) && e.rc2 * a > 0))
            {
                throw std::invalid_argument("ufm derived coefficients are out of range");
            }
            if (shift && eps > 0)
            {
                e.offset = e.radial(e.rc2, 1).energy;
                if (!std::isfinite(e.offset))
                    throw std::invalid_argument("ufm cutoff energy is out of range");
            }
            table_[i * width_ + j] = table_[j * width_ + i] = e;
        }
    }
}

std::span<const GhostField> PairUhlenbeckFord::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_type, "PairUhlenbeckFord")};
    if (width_)
        return fields;
    return {};
}

void PairUhlenbeckFord::build(const BuildContext& ctx)
{
    loop_.build(ctx);
    special_.build(ctx.frame, weights_[0], weights_[1], weights_[2]);
}

void PairUhlenbeckFord::compute(const LaunchContext& ctx)
{
    const auto& frame = ctx.frame;
    const int* types = nullptr;
    if (width_)
    {
        if (!frame.has("atoms", kAtom_type.key))
            throw std::invalid_argument("ufm requires atoms.type_id for typed coefficients");
        types = frame.span(kAtom_type).data();
        for (int i = 0; i < frame.n_total(); ++i)
        {
            if (static_cast<std::size_t>(types[i]) >= width_)
                throw std::invalid_argument("ufm needs coefficients for every atoms.type_id");
        }
    }
    const double rc2 = pair_cutoff() * pair_cutoff();
    const auto& list = md::PairLoop::covering_list(ctx, rc2, "ufm");
    const auto view = special_.rows(frame, list);
    struct Kernel
    {
        const Entry* table;
        std::size_t width;
        const int* type;
        double outer;
        const double* scales;
        [[nodiscard]] double cutoff_sq() const { return outer; }
        [[nodiscard]] const Entry* row(int i) const { return type ? table + width * type[i] : table; }
        [[nodiscard]] bool singular_at_zero(int i, int j) const { return row(i)[type ? type[j] : 0].epsilon > 0; }
        md::PairTerm term(const Entry* ri, int j, double w, double r2) const
        {
            const auto& e = ri[type ? type[j] : 0];
            if (r2 >= e.rc2 || e.epsilon == 0)
                return {};
            return e.radial(r2, w);
        }
        md::PairTerm operator()(const Entry* ri, const md::PairSite& p, const md::PairChunk& /*unused*/) const
        {
            return term(ri, p.j, scales ? scales[p.entry] : 1, p.r2);
        }
    };
    const Kernel kernel{table_.data(), width_, types, rc2, view.scales};
    if (view.direct)
    {
        loop_.run(ctx, view.rows, internal::SpecialPairRows::Direct{kernel, special_.topology(frame)}).flush_to(ctx);
    }
    else
    {
        loop_.run(ctx, view.rows, kernel).flush_to(ctx);
    }
}
} // namespace ATV::cpu
