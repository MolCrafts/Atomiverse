/// @file cpu/multiscale/internal/midpoint_correction.cpp
#include "atomiverse/cpu/multiscale/internal/midpoint_correction.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <ranges>
#include <stdexcept>

namespace ATV::cpu::multiscale::internal
{
namespace
{

bool finite(const Vec3& v) { return std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z()); }

// Compare a short sum with zero without rounding a value just outside
// a weight bound onto the bound. Grow a nonoverlapping expansion with
// FastTwoSum. Each input contributes at most one part.
bool positive_sum(std::array<double, 7> terms)
{
    for (std::size_t i = 1; i < terms.size(); ++i)
    {
        for (std::size_t j = 0; j < i; ++j)
        {
            if (std::abs(terms[i]) < std::abs(terms[j]))
                std::swap(terms[i], terms[j]);
            const double sum = terms[i] + terms[j];
            terms[j] -= sum - terms[i];
            terms[i] = sum;
        }
    }
    for (const double term : std::views::reverse(terms))
    {
        if (term != 0)
            return term > 0;
    }
    return false;
}

} // namespace

MidpointCorrection::MidpointCorrection(std::span<const double> beta, int ny, int nz, std::span<const double> weights,
                                       MidpointRule rule)
    : rule_(rule)
{
    if (rule != MidpointRule::Product && rule != MidpointRule::Cross)
        throw std::invalid_argument("MidpointCorrection: unknown midpoint rule");
    if (beta.empty() || beta.size() > 136 || ny < 2 || ny > 12 || nz < 2 || nz > 12)
        throw std::invalid_argument("MidpointCorrection: expected 1 to 136 layers and transverse sizes in [2, 12]");
    for (double value : beta)
    {
        if (!(value >= 1e-5 && value <= 1))
            throw std::invalid_argument("MidpointCorrection: expected solid fractions in [1e-5, 1]");
    }
    if (weights.empty() || weights.size() > 5)
        throw std::invalid_argument("MidpointCorrection: expected one to five symmetric pairs");
    std::array<double, 7> norm{-2.};
    std::array<double, 7> upper{-1., -1e-12};
    std::array<double, 7> lower{1., -1e-12};
    double sum = 0;
    for (std::size_t i = 0; i < weights.size(); ++i)
    {
        const double p = weights[i];
        if (!(std::abs(p) <= 2))
            throw std::invalid_argument("MidpointCorrection: expected finite weights of magnitude at most two");
        norm[i + 2] = std::abs(p);
        upper[i + 2] = p;
        lower[i + 2] = -p;
        sum += p;
    }
    if (positive_sum(norm) || positive_sum(upper) || positive_sum(lower))
        throw std::invalid_argument("MidpointCorrection: weights must sum to one with absolute sum at most two");

    beta_.assign(beta.begin(), beta.end());
    midpoint_.resize(static_cast<std::size_t>(ny) * nz);
    reaction_.resize(midpoint_.size());
    result_.resize((beta.size() + 1) * ny * nz);

    // Store displacements in node indices. Fold a missing x pair together,
    // and combine coincident taps when a periodic line is shorter than the filter.
    const std::array extent{static_cast<int>(beta.size()), ny, nz};
    const std::array stride{ny * nz, nz, 1};
    for (int i = 0; i < 3; ++i)
    {
        for (int q = 0; q < extent[i]; ++q)
        {
            const auto offset = [&](int d) {
                if (i == 0)
                    return d * stride[i];
                return (((q + d) % extent[i] + extent[i]) % extent[i] - q) * stride[i];
            };
            auto& row = axes_[i].emplace_back();
            row.step = offset(1);
            for (int k = 0; k < static_cast<int>(weights.size()); ++k)
            {
                const int d = i == 0 && (q < k || q + k >= extent[i]) ? 0 : k;
                const double coefficient = .5 * (weights[k] + (k == 0 ? 1 - sum : 0));
                for (int index : {offset(-d), offset(1 + d)})
                {
                    // P u = u[0] + sum p[d] (u[d] - u[0]). The anchor tap is implicit.
                    if (index == 0)
                        continue;
                    const auto term = std::ranges::find(row.terms, index, &Term::offset);
                    if (term == row.terms.end())
                    {
                        row.terms.push_back({index, coefficient});
                    }
                    else
                    {
                        term->coefficient += coefficient;
                    }
                }
            }
        }
    }
}

double MidpointCorrection::diagonals(std::span<const Vec3> u, const Stencil& second, int n, int a, int b, int axis,
                                     int j, double weight)
{
    const int c = a + second.step;
    const int d = b + second.step;
    // The diagonals a--d and c--b share a face midpoint.
    // Express the shifted first-axis midpoints relative to vertex a.
    const auto delta = [&](int node, int k) { return u[node][k] - u[a][k]; };
    double mi = midpoint_[n][axis];
    double mj = midpoint_[n][j];
    const auto shift = [&](int offset, int k) {
        return delta(a + offset, k) + (midpoint_[n + offset][k] - midpoint_[n][k]);
    };
    // In the cross rule L_j H_i uses the two adjacent first-axis midpoints.
    // The remaining (H_j - L_j) L_i acts on endpoint averages. The nearest
    // tap is always stored, even when its folded coefficient vanishes.
    const auto pair_weight = [&](const Term& term) {
        return .5 * (term.coefficient - (term.offset == second.step ? .5 : 0.));
    };
    if (rule_ == MidpointRule::Cross)
    {
        mi += .5 * shift(second.step, axis);
        mj += .5 * shift(second.step, j);
        for (const auto& term : second.terms)
        {
            const auto pair = [&](int k) { return delta(a + term.offset, k) + (u[b + term.offset][k] - u[b][k]); };
            mi += pair_weight(term) * pair(axis);
            mj += pair_weight(term) * pair(j);
        }
    }
    else
    {
        for (const auto& [offset, p] : second.terms)
        {
            mi += p * shift(offset, axis);
            mj += p * shift(offset, j);
        }
    }
    const double plus = (2 * mi - delta(d, axis)) + (2 * mj - delta(d, j));
    const double minus = (2 * mi - delta(c, axis) - delta(b, axis)) - (2 * mj - delta(c, j) - delta(b, j));
    const double fp = weight * plus;
    const double fm = weight * minus;
    for (int node : {a, d})
    {
        result_[node][axis] += fp;
        result_[node][j] += fp;
    }
    for (int node : {c, b})
    {
        result_[node][axis] += fm;
        result_[node][j] -= fm;
    }
    const double ri = -2 * (fp + fm);
    const double rj = -2 * (fp - fm);
    if (rule_ == MidpointRule::Cross)
    {
        // Route L_j through the H_i transpose below. Scatter L_i directly.
        for (int row : {n, n + second.step})
        {
            reaction_[row][axis] += .5 * ri;
            reaction_[row][j] += .5 * rj;
        }
        for (const auto& term : second.terms)
        {
            for (int node : {a, b})
            {
                const double p = pair_weight(term);
                result_[node + term.offset][axis] += p * ri;
                result_[node + term.offset][j] += p * rj;
                result_[node][axis] -= p * ri;
                result_[node][j] -= p * rj;
            }
        }
    }
    else
    {
        reaction_[n][axis] += ri;
        reaction_[n][j] += rj;
        for (const auto& [offset, p] : second.terms)
        {
            reaction_[n + offset][axis] += p * ri;
            reaction_[n + offset][j] += p * rj;
            reaction_[n][axis] -= p * ri;
            reaction_[n][j] -= p * rj;
        }
    }
    return .5 * fp * plus + .5 * fm * minus;
}

double MidpointCorrection::plane(std::span<const Vec3> u, int x, int axis, double weight)
{
    const int area = static_cast<int>(midpoint_.size());
    const int nz = static_cast<int>(axes_[2].size());
    const int base = x * area;
    const auto stencil = [&](int n, int i) -> const Stencil& {
        const int q = i == 0 ? x : (i == 1 ? n / nz : n % nz);
        return axes_[i][q];
    };

    // A: store P_i u minus the local anchor. Subtract before weighting so
    // large rigid translations cancel even for nonbinary coefficients.
    for (int n = 0; n < area; ++n)
    {
        midpoint_[n] = {};
        reaction_[n] = {};
        for (const auto& [offset, p] : stencil(n, axis).terms)
        {
            for (int c = axis; c < 3; ++c)
                midpoint_[n][c] += p * (u[base + n + offset][c] - u[base + n][c]);
        }
    }

    // Apply B and its negative transpose one bond at a time. For an edge
    // the squared row scale is 2w. Each diagonal has squared scale w.
    double energy = 0;
    for (int n = 0; n < area; ++n)
    {
        const int a = base + n;
        const int b = a + stencil(n, axis).step;
        const double edge = 2 * midpoint_[n][axis] - (u[b][axis] - u[a][axis]);
        const double load = 2 * weight * edge;
        energy += .5 * load * edge;
        result_[a][axis] += load;
        result_[b][axis] += load;
        reaction_[n][axis] -= 2 * load;

        for (int j = axis + 1; j < 3; ++j)
        {
            energy += diagonals(u, stencil(n, j), n, a, b, axis, j, weight);
        }
    }

    // P_i transpose: send the full load to the anchor and transpose
    // each difference with equal and opposite contributions.
    for (int n = 0; n < area; ++n)
    {
        for (int c = axis; c < 3; ++c)
            result_[base + n][c] += reaction_[n][c];
        for (const auto& [offset, p] : stencil(n, axis).terms)
        {
            for (int c = axis; c < 3; ++c)
            {
                const double load = p * reaction_[n][c];
                result_[base + n + offset][c] += load;
                result_[base + n][c] -= load;
            }
        }
    }
    return energy;
}

double MidpointCorrection::evaluate(std::span<const Vec3> displacement, std::span<Vec3> force)
{
    if (displacement.size() != result_.size() || force.size() != result_.size())
        throw std::invalid_argument("MidpointCorrection: supply one displacement and force per node");
    const std::less<> less;
    if (less(displacement.data(), force.data() + force.size()) &&
        less(force.data(), displacement.data() + displacement.size()))
        throw std::invalid_argument("MidpointCorrection: supply disjoint displacement and force spans");
    if (!std::ranges::all_of(displacement, finite))
        throw std::invalid_argument("MidpointCorrection: expected finite displacements");

    std::ranges::fill(result_, Vec3::zeros());
    double energy = 0;
    const int layers = static_cast<int>(beta_.size());
    for (int x = 0; x <= layers; ++x)
    {
        const double left = x == 0 ? 0 : beta_[x - 1];
        const double right = x == layers ? 0 : beta_[x];
        if (x < layers)
            energy += plane(displacement, x, 0, right);
        for (int axis : {1, 2})
            energy += plane(displacement, x, axis, .5 * (left + right));
    }
    if (!std::isfinite(energy) || !std::ranges::all_of(result_, finite))
        throw std::invalid_argument("MidpointCorrection: unrepresentable energy or force");
    std::ranges::copy(result_, force.begin());
    return energy;
}

} // namespace ATV::cpu::multiscale::internal
