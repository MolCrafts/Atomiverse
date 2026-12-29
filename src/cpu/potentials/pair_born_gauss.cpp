/// @brief Bomont and Bretonnet, J. Chem. Phys. 124, 054504 (2006).
#include "atomiverse/cpu/potentials/pair_born_gauss.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu
{
namespace
{
// Return −U'(r) and U(r) together so both use the same two exponentials.
template <class T>
std::pair<T, T> radial(T r, T a0, T alpha, T a1, T beta, T r0)
{
    using std::exp;
    const T d = r - r0;
    const T born = a0 * exp(-alpha * r);
    const T gauss = a1 * exp(-beta * d * d);
    return {alpha * born - T(2.) * beta * d * gauss, born - gauss};
}
} // namespace

PairBornGauss::PairBornGauss(double a0, double alpha, double a1, double beta, double r0, double cutoff,
                             bool energy_shift, std::array<double, 3> special)
    : PairBornGauss({{{0, 0}, {a0, alpha, a1, beta, r0}}}, cutoff, energy_shift, special)
{
    width_ = 0;
}

PairBornGauss::PairBornGauss(const TypePairs& coeffs, double cutoff, bool energy_shift, std::array<double, 3> special)
    : PairPotential(cutoff), weights_(special), energy_shift_(energy_shift)
{
    if (!(cutoff > 0 && std::isnormal(cutoff * cutoff)))
        throw std::invalid_argument("born/gauss needs a positive cutoff with representable square");
    for (double w : weights_)
    {
        if (!(w >= 0 && w <= 1))
            throw std::invalid_argument("born/gauss special weights must be in [0,1]");
    }
    for (const auto& [key, v] : coeffs)
    {
        const auto [i, j] = key;
        if (i < 0 || j < 0 || (i != j && coeffs.contains({j, i})))
            throw std::invalid_argument("born/gauss requires unique unordered nonnegative type pairs");
        width_ = std::max(width_, static_cast<std::size_t>(std::max(i, j)) + 1);
        if (v[1] <= 0 || v[3] <= 0 || !std::ranges::all_of(v, [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument("born/gauss requires finite coefficients and positive alpha and beta");
    }
    if (width_ == 0 || width_ > table_.max_size() / width_ || coeffs.size() != width_ * (width_ + 1) / 2)
        throw std::invalid_argument("born/gauss needs every type pair starting from type 0");
    table_.resize(width_ * width_);
    for (const auto& [key, v] : coeffs)
    {
        const auto [i, j] = key;
        const auto [a0, alpha, a1, beta, r0] = v;
        const double offset = energy_shift ? radial(cutoff, a0, alpha, a1, beta, r0).second : 0;
        if (!std::isfinite(offset))
            throw std::invalid_argument("born/gauss cutoff energy is not representable");
        table_[i * width_ + j] = table_[j * width_ + i] = {a0, alpha, a1, beta, r0, offset};
    }
}

std::variant<PairBornGauss::Coefficients, PairBornGauss::TypePairs> PairBornGauss::coeffs() const
{
    const auto row = [](const Entry& e) { return Coefficients{e.a0, e.alpha, e.a1, e.beta, e.r0}; };
    if (!width_)
        return row(table_.front());
    TypePairs pairs;
    for (std::size_t i = 0; i < width_; ++i)
    {
        for (std::size_t j = i; j < width_; ++j)
            pairs.emplace_hint(pairs.end(), std::pair{i, j}, row(table_[i * width_ + j]));
    }
    return pairs;
}

std::span<const GhostField> PairBornGauss::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_type, "PairBornGauss")};
    if (width_)
        return fields;
    return {};
}

void PairBornGauss::build(const BuildContext& ctx)
{
    loop_.build(ctx);
    special_.build(ctx.frame, weights_[0], weights_[1], weights_[2]);
}

void PairBornGauss::compute(const LaunchContext& ctx)
{
    const auto& f = ctx.frame;
    const int* types = nullptr;
    if (width_)
    {
        if (!f.has("atoms", kAtom_type.key))
            throw std::invalid_argument("born/gauss requires atoms.type_id for typed coefficients");
        types = f.span(kAtom_type).data();
        for (int i = 0; i < f.n_total(); ++i)
        {
            if (static_cast<std::size_t>(types[i]) >= width_)
                throw std::invalid_argument("born/gauss needs coefficients for every atoms.type_id");
        }
    }
    const double rc2 = pair_cutoff() * pair_cutoff();
    const auto view = special_.rows(f, md::PairLoop::covering_list(ctx, rc2, "born/gauss"));
    struct Kernel
    {
        const Entry* table;
        std::size_t width;
        const int* type;
        double outer;
        const double* scales;
        [[nodiscard]] double cutoff_sq() const { return outer; }
        [[nodiscard]] const Entry* row(int i) const { return type ? table + width * type[i] : table; }
        const Entry& coeff(const Entry* ri, int j) const { return ri[type ? type[j] : 0]; }
        [[nodiscard]] bool singular_at_zero(int i, int j) const
        {
            const auto& e = coeff(row(i), j);
            return e.a0 != 0 || (e.a1 != 0 && e.r0 != 0);
        }

        void prepare(const Entry* ri, const double* r2, const int* j, int count, md::PairChunk& c) const
        {
            using B = xsimd::batch<double>;
            constexpr int lanes = static_cast<int>(B::size);
            for (int k = 0; k < count; k += lanes)
            {
                // PairLoop pads distances only. Repeat the last valid partner in the tail.
                alignas(64) double a0[lanes];
                alignas(64) double alpha[lanes];
                alignas(64) double a1[lanes];
                alignas(64) double beta[lanes];
                alignas(64) double r0[lanes];
                alignas(64) double offset[lanes];
                for (int l = 0; l < lanes; ++l)
                {
                    const auto& e = coeff(ri, j[std::min(k + l, count - 1)]);
                    a0[l] = e.a0;
                    alpha[l] = e.alpha;
                    a1[l] = e.a1;
                    beta[l] = e.beta;
                    r0[l] = e.r0;
                    offset[l] = e.offset;
                }
                const B r = xsimd::sqrt(B::load_unaligned(r2 + k));
                const auto [force, energy] = radial(r, B::load_aligned(a0), B::load_aligned(alpha), B::load_aligned(a1),
                                                    B::load_aligned(beta), B::load_aligned(r0));
                (force / xsimd::select(r == B(0.), B(1.), r)).store_aligned(c.a + k);
                (energy - B::load_aligned(offset)).store_aligned(c.b + k);
            }
        }
        md::PairTerm operator()(const Entry* /*unused*/, const md::PairSite& p, const md::PairChunk& c) const
        {
            const double w = scales ? scales[p.entry] : 1;
            return {w * c.a[p.k], w * c.b[p.k]};
        }
        md::PairTerm term(const Entry* ri, int j, double w, double r2) const
        {
            const auto& e = coeff(ri, j);
            const double r = std::sqrt(r2);
            const auto [force, energy] = radial(r, e.a0, e.alpha, e.a1, e.beta, e.r0);
            return {r == 0 ? 0 : w * force / r, w * (energy - e.offset)};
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
