/// @brief LAMMPS 22 Jul 2025 Update 4, PairMIECut::init_one and compute.
#include "atomiverse/cpu/potentials/pair_mie_cut.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu {

// Factor out the larger power. The remaining exponential has a nonpositive
// argument, and expm1 retains the difference even for adjacent exponents.
// prefactor = C epsilon (n-m), so no large normalization enters the subtraction.
md::PairTerm PairMieCut::Entry::radial(double r, double weight) const {
    if (prefactor == 0)
        return {};
    const double x = sigma / r;
    const bool repulsive = x > 1;
    const double exponent = repulsive ? n : m;
    const double log_x = std::log(x);
    const double power = std::pow(x, exponent);
    // The well depth can bring an out-of-range power back into range.
    const double base =
        std::isnormal(power)
            ? prefactor * power
            : std::exp(std::fma(exponent, log_x, std::log(prefactor)));
    const double arg = -gap * std::abs(log_x);
    const double delta = std::expm1(arg);
    const double energy = base * ((repulsive ? -delta : delta) / gap);
    // r F = prefactor x^n + m U. On the attractive side compute x^(n-m)
    // directly: adding one to expm1 can erase the repulsive term.
    const double force = (repulsive ? base : base * std::exp(arg)) + m * energy;
    return {weight * force / (r * r), weight * (energy - offset)};
}

PairMieCut::PairMieCut(double epsilon, double sigma, double n, double m,
                       double cutoff, bool shift, std::array<double, 3> special)
    : PairMieCut({{{0, 0}, {epsilon, sigma, n, m}}}, cutoff, "geometric", shift,
                 special) {
    width_ = 0;
}

PairMieCut::PairMieCut(
    const std::map<std::pair<int, int>, std::vector<double>>& coeffs,
    double cutoff, const std::string& mix, bool shift,
    std::array<double, 3> special)
    : PairPotential(0), weights_(special) {
    if (!(cutoff > 0 && std::isfinite(cutoff)) || coeffs.empty())
        throw std::invalid_argument(
            "mie/cut requires a positive finite cutoff and coefficients");
    for (double w : special)
        if (!std::isfinite(w))
            throw std::invalid_argument(
                "mie/cut requires finite special weights");
    if (mix != "geometric" && mix != "arithmetic" && mix != "sixthpower")
        throw std::invalid_argument(
            "mie/cut mix must be geometric, arithmetic or sixthpower");
    for (const auto& [key, v] : coeffs) {
        auto [i, j] = key;
        if (i < 0 || j < 0 || (i != j && coeffs.contains({j, i})))
            throw std::invalid_argument(
                "mie/cut requires unique unordered nonnegative type pairs");
        width_ = std::max(width_, static_cast<std::size_t>(std::max(i, j)) + 1);
        if ((v.size() != 4 && v.size() != 5)
            || !(v[0] >= 0 && v[1] > 0 && v[2] > v[3] && v[3] > 0)
            || (v.size() == 5 && !(v[4] > 0))
            || !std::ranges::all_of(v,
                                    [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument(
                "mie/cut requires finite epsilon >= 0, sigma > 0, n > m > 0 "
                "and optional cutoff > 0");
    }
    for (std::size_t i = 0; i < width_; ++i)
        if (!coeffs.contains({i, i}))
            throw std::invalid_argument(
                "mie/cut needs a diagonal for every type starting at 0");
    table_.resize(width_ * width_);
    const auto geometric = [](double x, double y) {
        if (x == y || x == 0 || y == 0)
            return std::min(x, y);
        // Keep the product in range and round only one square root.
        int ex, ey;
        const double product = std::frexp(x, &ex) * std::frexp(y, &ey);
        const int power = ex + ey;
        return std::ldexp(std::sqrt(std::ldexp(product, power % 2)), power / 2);
    };
    const auto distance = [&](double x, double y) {
        if (mix == "arithmetic")
            return std::midpoint(x, y);
        if (mix == "sixthpower") {
            if (x == y)
                return x;
            const auto [lo, hi] = std::minmax(x, y);
            return hi * std::pow(0.5 * (1 + std::pow(lo / hi, 6)), 1.0 / 6);
        }
        return geometric(x, y);
    };
    const auto radius = [cutoff](const auto& v) {
        return v.size() == 5 ? v[4] : cutoff;
    };
    for (std::size_t i = 0; i < width_; ++i) {
        const auto& x = coeffs.at({i, i});
        for (std::size_t j = i; j < width_; ++j) {
            auto it = coeffs.find({i, j});
            if (it == coeffs.end())
                it = coeffs.find({j, i});
            double eps, sigma, n, m, gap, rc;
            // Mixing and normalization can underflow even for positive depths.
            bool interacting;
            if (it != coeffs.end()) {
                const auto& v = it->second;
                eps = v[0];
                interacting = eps > 0;
                sigma = v[1];
                n = v[2];
                m = v[3];
                gap = n - m;
                rc = radius(v);
            } else {
                const auto& y = coeffs.at({j, j});
                interacting = x[0] > 0 && y[0] > 0;
                eps = geometric(x[0], y[0]);
                if (mix == "sixthpower") {
                    const auto [lo, hi] = std::minmax(x[1], y[1]);
                    const double r = lo / hi;
                    // Fold the size ratio into the depth one factor at a time.
                    // r^3 alone can underflow even when the mixed depth is finite.
                    eps = eps * r * r * (2 * r / (1 + std::pow(r, 6)));
                }
                sigma = distance(x[1], y[1]);
                n = distance(x[2], y[2]);
                m = distance(x[3], y[3]);
                // Adjacent exponents can round to the same mixed value.
                gap = n - m;
                if (mix == "arithmetic")
                    gap = std::midpoint(x[2] - x[3], y[2] - y[3]);
                else if (mix == "geometric" && gap < 0.01 * n) {
                    // Rationalize n-m as n (1 - m²/n²) / (1 + m/n).
                    const double dx = (x[2] - x[3]) / x[2];
                    const double dy = (y[2] - y[3]) / y[2];
                    gap = n * (dx + (x[3] / x[2]) * dy) / (1 + m / n);
                } else if (mix == "sixthpower") {
                    // Factor a^6-b^6 = (a-b) D(a,b). Scale all D by n^5
                    // so the diagonal gaps survive even when n rounds to m.
                    const auto divided = [](double a, double b) {
                        const double aa = a * a, bb = b * b;
                        return (a + b) * (aa * aa + aa * bb + bb * bb);
                    };
                    const auto contribution = [&](const auto& v) {
                        return (v[2] - v[3]) * divided(v[2] / n, v[3] / n);
                    };
                    gap = std::midpoint(contribution(x), contribution(y))
                          / divided(1, m / n);
                }
                rc = distance(radius(x), radius(y));
            }
            const double prefactor =
                eps * n * std::exp((m / gap) * std::log1p(gap / m));
            const double scale = prefactor / gap;
            const double a = scale * std::pow(sigma, n),
                         b = scale * std::pow(sigma, m);
            // Use separate powers only when their coefficients are normal
            // and subtraction loses at most a few digits to the exponent gap.
            Entry e{n,
                    m,
                    gap,
                    sigma,
                    prefactor,
                    rc * rc,
                    0,
                    a,
                    b,
                    n * a,
                    m * b,
                    gap >= 0.01 * n && std::isnormal(a) && std::isnormal(b)
                        && std::isnormal(n * a) && std::isnormal(m * b),
                    interacting};
            if (shift)
                e.offset = e.radial(rc, 1).energy;
            if (!(gap > 0 && m > 0 && sigma > 0 && e.rc2 > 0)
                || !std::isfinite(prefactor) || !std::isfinite(sigma)
                || !std::isfinite(e.rc2) || !std::isfinite(e.offset))
                throw std::invalid_argument(
                    "mie/cut cannot represent derived coefficients");
            table_[i * width_ + j] = table_[j * width_ + i] = e;
            cutoff_ = std::max(cutoff_, rc);
            lj_ &= n == 12 && m == 6;
        }
    }
}

std::span<const GhostField> PairMieCut::declare_ghosts() const {
    static constexpr std::array fields = {
        GhostField::read_stable(kAtom_type, "PairMieCut")};
    if (width_)
        return fields;
    return {};
}

void PairMieCut::build(const BuildContext& ctx) {
    loop_.reset();
    special_.build(ctx.frame, weights_[0], weights_[1], weights_[2]);
}

void PairMieCut::compute(const LaunchContext& ctx) {
    const auto& f = ctx.frame;
    const int* types = nullptr;
    if (width_) {
        if (!f.has("atoms", kAtom_type.key))
            throw std::invalid_argument(
                "mie/cut requires atoms.type_id for typed coefficients");
        types = f.span(kAtom_type).data();
        for (int i = 0; i < f.n_total(); ++i)
            if (static_cast<std::size_t>(types[i]) >= width_)
                throw std::invalid_argument(
                    "mie/cut needs coefficients for every atoms.type_id");
    }
    const double rc2 = cutoff_ * cutoff_;
    const auto* list = md::PairLoop::covering_list(ctx, rc2);
    if (!list)
        throw std::runtime_error(
            "mie/cut requires a NeighborList covering every pair cutoff");
    const auto view = special_.rows(f, *list);
    auto walk = [&]<bool LJ>() {
        struct Kernel {
            const Entry* table;
            std::size_t width;
            const int* type;
            double outer;
            const double* scales;
            double cutoff_sq() const { return outer; }
            const Entry* row(int i) const {
                return type ? table + width * type[i] : table;
            }
            const Entry& coeff(const Entry* row, int j) const {
                return row[type ? type[j] : 0];
            }
            bool singular_at_zero(int i, int j) const {
                return coeff(row(i), j).interacting;
            }
            void prepare(const Entry* row, const double* r2, const int* j,
                         int count, md::PairChunk& c) const
                requires(!LJ)
            {
                using B = xsimd::batch<double>;
                constexpr int W = static_cast<int>(B::size);
                for (int k = 0; k < count; ++k) {
                    const auto& e = coeff(row, j[k]);
                    const bool active = e.separated && r2[k] < e.rc2;
                    c.a[k] = active ? e.n / 2 : 0;
                    c.b[k] = active ? e.m / 2 : 0;
                }
                for (int k = count; k % W; ++k)
                    c.a[k] = c.b[k] = 0;
                for (int k = 0; k < count; k += W) {
                    const B logq = -xsimd::log(B::load_unaligned(r2 + k));
                    xsimd::exp(logq * B::load_aligned(c.a + k))
                        .store_aligned(c.a + k);
                    xsimd::exp(logq * B::load_aligned(c.b + k))
                        .store_aligned(c.b + k);
                }
            }
            md::PairTerm operator()(const Entry* row, const md::PairSite& p,
                                    const md::PairChunk& c) const {
                const auto& e = coeff(row, p.j);
                if (p.r2 >= e.rc2 || p.r2 == 0)
                    return {};
                const double q = 1 / p.r2;
                const double s = LJ ? q * q * q : c.b[p.k],
                             r = LJ ? s * s : c.a[p.k];
                const double w = scales ? scales[p.entry] : 1;
                if (!e.separated || !std::isnormal(r) || !std::isnormal(s))
                    return e.radial(std::sqrt(p.r2), w);
                // Even well-separated exponents can produce nearly equal
                // powers near sigma or when both exponents are tiny.
                const double rep = e.a * r, attr = e.b * s;
                const double energy = rep - attr;
                if (std::abs(energy) < 0.001 * attr)
                    return e.radial(std::sqrt(p.r2), w);
                return {w * (e.na * r - e.mb * s) * q, w * (energy - e.offset)};
            }
            // Lists exceeding the reserved special-row cache use direct weights.
            md::PairTerm term(const Entry* row, int j, double w,
                              double r2) const {
                const auto& e = coeff(row, j);
                if (r2 >= e.rc2)
                    return {};
                return e.radial(std::sqrt(r2), w);
            }
        };
        const Kernel kernel{table_.data(), width_, types, rc2, view.scales};
        if (view.direct)
            loop_
                .run(ctx, view.rows,
                     internal::SpecialPairRows::Direct{kernel,
                                                       special_.topology(f)})
                .flush_to(ctx);
        else
            loop_.run(ctx, view.rows, kernel).flush_to(ctx);
    };
    if (lj_)
        walk.template operator()<true>();
    else
        walk.template operator()<false>();
}
} // namespace ATV::cpu
