/// @brief Soft-core class-II 9-6 well with sixth-power mixing.
#include "atomiverse/cpu/potentials/class2/pair_lj_class2_soft.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/potentials/class2/lj_class2_table.h"

namespace ATV::cpu
{
// Beutler et al., Chem. Phys. Lett. 222, 529 (1994), applied to the 9-6 well.
// For q = r², D = α(1−λ)² + q³/σ⁶ and A = ελⁿ, U = A(2D^(-3/2) − 3/D).
// The force factor −2 dU/dq = 18 A q² σ⁻⁶ D⁻² (1/√D − 1) shares 1/D and
// its square root with U. A softened overlap has exactly zero force.
md::PairTerm PairLJClass2Soft::Entry::radial(double q, double weight) const
{
    if (strength == 0)
        return {};
    const double q2s = q * q * inv_sigma6;
    const double t = 1 / (soft + q * q2s);
    const double u = std::sqrt(t);
    const double a = strength * t;
    return {18 * weight * a * q2s * t * (u - 1), weight * (a * (2 * u - 3) - offset)};
}

PairLJClass2Soft::PairLJClass2Soft(double epsilon, double sigma, double cutoff, double alpha, double n, double lambda,
                                   bool shift, std::array<double, 3> special)
    : PairLJClass2Soft({{{0, 0}, {epsilon, sigma, lambda}}}, cutoff, alpha, n, shift, special)
{
    width_ = 0;
}

PairLJClass2Soft::PairLJClass2Soft(const std::map<std::pair<int, int>, std::vector<double>>& coeffs, double cutoff,
                                   double alpha, double n, bool shift, std::array<double, 3> special)
    : PairPotential(0), weights_(special)
{
    if (!(alpha > 0 && std::isfinite(alpha) && n > 0 && std::isfinite(n)))
        throw std::invalid_argument("lj/class2/soft requires finite positive alpha and n");
    for (double w : special)
    {
        if (!(w >= 0 && w <= 1))
            throw std::invalid_argument("lj/class2/soft requires special weights in [0,1]");
    }

    std::vector<LJTypeCoeff> rows;
    std::map<std::pair<int, int>, double> coupling;
    for (const auto& [key, v] : coeffs)
    {
        const auto [i, j] = key;
        if ((v.size() != 3 && v.size() != 4) || !(v[2] >= 0 && v[2] <= 1))
            throw std::invalid_argument("lj/class2/soft needs epsilon, sigma, lambda in [0,1] and optional cutoff");
        if (!coupling.emplace(std::minmax(i, j), v[2]).second)
            throw std::invalid_argument("lj/class2/soft needs unique unordered type pairs");
        rows.push_back({i, j, v[0], v[1], v.size() == 4 ? v[3] : cutoff});
    }
    LJClass2TypeTable wells(std::move(rows), cutoff);
    const int count = wells.named_types();
    for (int i = 0; i < count; ++i)
    {
        if (!coupling.contains({i, i}))
            throw std::invalid_argument("lj/class2/soft needs diagonal coefficients starting at type zero");
    }
    wells.build(count);
    set_pair_cutoff_(wells.max_cutoff());
    width_ = count;
    table_.resize(width_ * width_);
    for (int i = 0; i < count; ++i)
    {
        for (int j = i; j < count; ++j)
        {
            const auto it = coupling.find({i, j});
            const double lambda = it == coupling.end() ? coupling.at({i, i}) : it->second;
            if (it == coupling.end() && lambda != coupling.at({j, j}))
                throw std::invalid_argument("lj/class2/soft needs explicit cross coefficients for unequal lambdas");
            const auto& p = wells(i, j);
            Entry e{p.cut_ljsq, p.epsilon * std::pow(lambda, n), 1 / std::pow(p.sigma, 6),
                    alpha * (1 - lambda) * (1 - lambda), 0};
            if (shift)
                e.offset = e.radial(e.rc2, 1).energy;
            if (!std::isnormal(e.rc2) || !std::isnormal(e.inv_sigma6) || !std::isfinite(e.strength) ||
                !std::isfinite(e.offset) || (lambda < 1 && e.soft == 0))
                throw std::invalid_argument("lj/class2/soft cannot represent derived coefficients");
            table_[width_ * i + j] = table_[width_ * j + i] = e;
        }
    }
}

std::span<const GhostField> PairLJClass2Soft::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_type, "PairLJClass2Soft")};
    if (width_)
        return fields;
    return {};
}

void PairLJClass2Soft::build(const BuildContext& ctx)
{
    loop_.build(ctx);
    special_.build(ctx.frame, weights_[0], weights_[1], weights_[2]);
}

void PairLJClass2Soft::compute(const LaunchContext& ctx)
{
    const auto& f = ctx.frame;
    const int* types = nullptr;
    if (width_)
    {
        if (!f.has("atoms", kAtom_type.key))
            throw std::invalid_argument("lj/class2/soft requires atoms.type_id for typed coefficients");
        types = f.span(kAtom_type).data();
        for (int i = 0; i < f.n_total(); ++i)
        {
            if (static_cast<std::size_t>(types[i]) >= width_)
                throw std::invalid_argument("lj/class2/soft needs coefficients for every atoms.type_id");
        }
    }
    const double rc2 = pair_cutoff() * pair_cutoff();
    const auto& list = md::PairLoop::covering_list(ctx, rc2, "lj/class2/soft");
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
        const Entry& coeff(const Entry* r, int j) const { return r[type ? type[j] : 0]; }
        [[nodiscard]] bool singular_at_zero(int i, int j) const
        {
            const auto& e = coeff(row(i), j);
            return e.strength != 0 && e.soft == 0;
        }
        md::PairTerm term(const Entry* r, int j, double weight, double q) const
        {
            const auto& e = coeff(r, j);
            return q < e.rc2 ? e.radial(q, weight) : md::PairTerm{};
        }
        md::PairTerm operator()(const Entry* r, const md::PairSite& p, const md::PairChunk& /*unused*/) const
        {
            return term(r, p.j, scales ? scales[p.entry] : 1, p.r2);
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
