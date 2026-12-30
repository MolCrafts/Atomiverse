/// @file core/lj_type_table.cpp
/// @brief Table completion for typed LJ (+ r⁻⁴).
#include "atomiverse/core/lj_type_table.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV
{
namespace
{

std::string row_text(int i, int j) { return "(" + std::to_string(i) + ", " + std::to_string(j) + ")"; }

void check_lj_row(const LJTypeCoeff& c)
{
    if (c.type_i < 0 || c.type_j < 0)
        throw std::invalid_argument("LJ type table: types must be >= 0, got " + row_text(c.type_i, c.type_j));
    if (!std::isfinite(c.epsilon) || c.epsilon < 0.0)
    {
        throw std::invalid_argument("LJ type table: epsilon must be finite and >= 0 for " +
                                    row_text(c.type_i, c.type_j));
    }
    if (!std::isfinite(c.sigma) || c.sigma <= 0.0)
        throw std::invalid_argument("LJ type table: sigma must be finite and > 0 for " + row_text(c.type_i, c.type_j));
    if (c.cutoff && (!std::isfinite(*c.cutoff) || *c.cutoff <= 0.0))
    {
        throw std::invalid_argument("LJ type table: a per-pair cutoff must be finite and > 0 for " +
                                    row_text(c.type_i, c.type_j));
    }
}

// Preserve equal lengths exactly at the cutoff. Split the roots only if
// forming the product loses range.
double geometric_mean(double x, double y)
{
    if (x == y)
        return x;
    const double product = x * y;
    return std::isnormal(product) ? std::sqrt(product) : std::sqrt(x) * std::sqrt(y);
}

bool same(double a, double b) { return std::fabs(a - b) <= 1e-12 * std::max(std::fabs(a), std::fabs(b)); }

} // namespace

LJTypeTable::LJTypeTable(std::vector<LJTypeCoeff> coeffs, double cutoff) : cutoff_(cutoff)
{
    if (!std::isfinite(cutoff) || cutoff <= 0.0)
        throw std::invalid_argument("LJ type table: the global cutoff must be finite and > 0");
    if (coeffs.empty())
    {
        throw std::invalid_argument("LJ type table: at least one coefficient row is required; there "
                                    "is no system-wide epsilon/sigma to fall back on");
    }
    for (const LJTypeCoeff& c : coeffs)
        check_lj_row(c);
    rows_ = std::move(coeffs);
}

void LJTypeTable::set_coeff(const LJTypeCoeff& row)
{
    check_lj_row(row);
    rows_.push_back(row);
}

void LJTypeTable::set_r4(std::vector<R4TypeCoeff> rows)
{
    for (const R4TypeCoeff& r : rows)
    {
        if (r.type_i < 0 || r.type_j < 0)
            throw std::invalid_argument("r^-4 attraction: types must be >= 0, got " + row_text(r.type_i, r.type_j));
        if (!std::isfinite(r.strength))
            throw std::invalid_argument("r^-4 attraction: strength must be finite for " + row_text(r.type_i, r.type_j));
        if (!std::isfinite(r.sigma) || r.sigma <= 0.0)
        {
            throw std::invalid_argument("r^-4 attraction: sigma must be finite and > 0 for " +
                                        row_text(r.type_i, r.type_j));
        }
        if (!std::isfinite(r.cutoff) || r.cutoff <= 0.0)
        {
            throw std::invalid_argument("r^-4 attraction: cutoff must be finite and > 0 for " +
                                        row_text(r.type_i, r.type_j));
        }
    }
    r4_ = std::move(rows);
}

double LJTypeTable::max_cutoff() const
{
    double rc = 0.0;
    for (const LJTypeCoeff& c : rows_)
        rc = std::max(rc, c.cutoff.value_or(cutoff_));
    for (const R4TypeCoeff& r : r4_)
        rc = std::max(rc, r.cutoff);
    return rc;
}

int LJTypeTable::named_types() const
{
    int top = -1;
    for (const LJTypeCoeff& c : rows_)
        top = std::max({top, c.type_i, c.type_j});
    for (const R4TypeCoeff& r : r4_)
        top = std::max({top, r.type_i, r.type_j});
    if (top == std::numeric_limits<int>::max())
        throw std::invalid_argument("LJ type table: type count exceeds the integer range");
    return top + 1;
}

// Waldman–Hagler: scale both lengths by the larger before taking powers.
// Only the size ratio enters the depth correction, never the cutoff ratio.
void LJTypeTable::sixthpower(const LJPairCoeff& a, const LJPairCoeff& b, LJPairCoeff& p)
{
    const auto cube_ratio = [](double x, double y) {
        const double t = std::min(x, y) / std::max(x, y);
        return t * t * t;
    };
    const double s = cube_ratio(a.sigma, b.sigma);
    const double c = cube_ratio(a.cut_lj, b.cut_lj);
    p.sigma = std::max(a.sigma, b.sigma) * std::pow(0.5 * (1 + s * s), 1.0 / 6);
    p.cut_lj = std::max(a.cut_lj, b.cut_lj) * std::pow(0.5 * (1 + c * c), 1.0 / 6);
    p.epsilon = geometric_mean(a.epsilon, b.epsilon) * (2 * s / (1 + s * s));
}

void LJTypeTable::build(int n_types, bool shift, LJCutMix rule)
{
    Mix mix = nullptr;
    switch (rule)
    {
    case LJCutMix::arithmetic:
        mix = [](const LJPairCoeff& a, const LJPairCoeff& b, LJPairCoeff& p) {
            p.epsilon = geometric_mean(a.epsilon, b.epsilon);
            p.sigma = std::midpoint(a.sigma, b.sigma);
            p.cut_lj = std::midpoint(a.cut_lj, b.cut_lj);
        };
        break;
    case LJCutMix::geometric:
        mix = [](const LJPairCoeff& a, const LJPairCoeff& b, LJPairCoeff& p) {
            p.epsilon = geometric_mean(a.epsilon, b.epsilon);
            p.sigma = geometric_mean(a.sigma, b.sigma);
            p.cut_lj = geometric_mean(a.cut_lj, b.cut_lj);
        };
        break;
    case LJCutMix::sixthpower:
        mix = sixthpower;
        break;
    default:
        throw std::invalid_argument("Unknown cutoff LJ mixing rule");
    }
    resolve(n_types, shift, mix, [](LJPairCoeff& p, bool shifted) {
        const double s6 = std::pow(p.sigma, 6);
        const double e = p.epsilon;
        p.lj1 = 48 * e * (s6 * s6);
        p.lj2 = 24 * e * s6;
        p.lj3 = 4 * e * (s6 * s6);
        p.lj4 = 4 * e * s6;
        if (shifted)
        {
            const double r = p.sigma / p.cut_lj;
            p.offset = 4 * e * (std::pow(r, 12) - std::pow(r, 6));
        }
    });
}

void LJTypeTable::resolve(int n_types, bool shift, Mix mix, Finish finish)
{
    const int n = std::max(n_types, named_types());
    auto at = [n](int a, int b) { return static_cast<std::size_t>(a) * n + b; };
    pairs_.assign(static_cast<std::size_t>(n) * n, {});
    for (const auto& c : rows_)
    {
        LJPairCoeff p{};
        p.epsilon = c.epsilon;
        p.sigma = c.sigma;
        p.cut_lj = c.cutoff.value_or(cutoff_);
        pairs_[at(c.type_i, c.type_j)] = pairs_[at(c.type_j, c.type_i)] = p;
    }
    for (int a = 0; a < n; ++a)
    {
        for (int b = a; b < n; ++b)
        {
            auto& p = pairs_[at(a, b)];
            if (p.cut_lj == 0.0)
            {
                const auto& aa = pairs_[at(a, a)];
                const auto& bb = pairs_[at(b, b)];
                if ((aa.cut_lj == 0.0) || (bb.cut_lj == 0.0))
                    continue;
                mix(aa, bb, p);
            }
            p.cut_ljsq = p.cut_lj * p.cut_lj;
            finish(p, shift);
            pairs_[at(b, a)] = p;
        }
    }

    for (const R4TypeCoeff& r : r4_)
    {
        const double s2 = r.sigma * r.sigma;
        const double a4 = r.strength * s2 * s2;
        const double rc2 = r.cutoff * r.cutoff;
        for (const std::size_t ab : {at(r.type_i, r.type_j), at(r.type_j, r.type_i)})
        {
            LJPairCoeff& p = pairs_[ab];
            p.r4_a = a4;
            p.r4_cutsq = rc2;
            p.r4_rc5inv = 1.0 / (rc2 * rc2 * r.cutoff);
            p.r4_e0 = 5.0 * a4 / (rc2 * rc2);
        }
    }
    n_types_ = n;
}

bool LJTypeTable::lorentz_berthelot_uniform() const
{
    if (has_r4())
        return false;
    for (int a = 0; a < n_types_; ++a)
    {
        for (int b = 0; b < n_types_; ++b)
        {
            const LJPairCoeff& p = (*this)(a, b);
            const LJPairCoeff& pa = (*this)(a, a);
            const LJPairCoeff& pb = (*this)(b, b);
            if (!same(p.epsilon, geometric_mean(pa.epsilon, pb.epsilon)))
                return false;
            if (p.epsilon == 0.0)
                continue;
            if (!same(p.sigma, std::midpoint(pa.sigma, pb.sigma)) || !same(p.cut_lj, cutoff_))
                return false;
        }
    }
    return true;
}

// Long-range tail prefactors of the pair.
LJTail lj_tail_pair(double epsilon, double sigma, double cut_lj, double n_i, double n_j)
{
    if (!(epsilon > 0.0) || !(cut_lj > 0.0))
        return {};
    constexpr double kPi = std::numbers::pi;
    const double sig2 = sigma * sigma;
    const double sig6 = sig2 * sig2 * sig2;
    const double rc3 = cut_lj * cut_lj * cut_lj;
    const double rc6 = rc3 * rc3;
    const double rc9 = rc3 * rc6;
    return {8.0 * kPi * n_i * n_j * epsilon * sig6 * (sig6 - 3.0 * rc6) / (9.0 * rc9),
            16.0 * kPi * n_i * n_j * epsilon * sig6 * (2.0 * sig6 - 3.0 * rc6) / (9.0 * rc9)};
}

LJTail LJTypeTable::tail(const std::vector<double>& counts) const { return sum_tail(counts, lj_tail_pair); }

LJTail LJTypeTable::sum_tail(const std::vector<double>& counts, Tail term) const
{
    if (counts.size() < static_cast<std::size_t>(n_types_))
        throw std::invalid_argument("LJ type table: tail needs one count per table type");
    // Total tail: add etail_ij for i <= j, again for i != j — the sum over
    // ordered pairs.
    LJTail total;
    for (int a = 0; a < n_types_; ++a)
    {
        for (int b = 0; b < n_types_; ++b)
        {
            const LJPairCoeff& c = (*this)(a, b);
            const LJTail t = term(c.epsilon, c.sigma, c.cut_lj, counts[static_cast<std::size_t>(a)],
                                  counts[static_cast<std::size_t>(b)]);
            total.energy += t.energy;
            total.virial += t.virial;
        }
    }
    return total;
}

} // namespace ATV
