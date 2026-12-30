#include "atomiverse/cpu/observe/resp_charges.h"

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/observe/esp_charges.h"
#include "atomiverse/cpu/observe/internal/esp_units.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <span>
#include <stdexcept>
#include <xsimd/xsimd.hpp>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu
{
namespace
{
// Atomic positions [Å], one array per axis.
struct Sites
{
    std::vector<double> x, y, z;
};

// Inverse distances [1/Bohr] from one probe to every site. False when a distance
// is zero or not finite.
bool inverse_distances(const Sites& sites, double px, double py, double pz, double* column)
{
    using Batch = xsimd::batch<double>;
    constexpr int width = Batch::size;
    const int n = static_cast<int>(sites.x.size());
    bool valid = true;
    int i = 0;
    for (; i <= n - width; i += width)
    {
        const auto dx = Batch(px) - Batch::load_unaligned(sites.x.data() + i);
        const auto dy = Batch(py) - Batch::load_unaligned(sites.y.data() + i);
        const auto dz = Batch(pz) - Batch::load_unaligned(sites.z.data() + i);
        const auto r2 = dx * dx + dy * dy + dz * dz;
        if (!xsimd::all((r2 > Batch(0.)) & xsimd::isfinite(r2)))
        {
            valid = false;
            continue;
        }
        (Batch(units::kBohrInAngstrom) / xsimd::sqrt(r2)).store_unaligned(column + i);
    }
    for (; i < n; ++i)
    {
        const double dx = px - sites.x[i];
        const double dy = py - sites.y[i];
        const double dz = pz - sites.z[i];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (!(r2 > 0) || !std::isfinite(r2))
        {
            valid = false;
            continue;
        }
        column[i] = units::kBohrInAngstrom / std::sqrt(r2);
    }
    return valid;
}

std::vector<double> probe_gram(const Sites& sites, const std::vector<std::array<double, 3>>& grid,
                               const std::vector<double>& v, const units::Conversion& probe, bool need_gram)
{
    const int n = static_cast<int>(sites.x.size());
    const int dim = n + 1;
    const std::size_t size = static_cast<std::size_t>(dim) * dim;
    std::vector<double> gram(need_gram ? size : 0);
    // Each column of the panel holds [1/r_1, ..., 1/r_n, V] for one probe.
    // One symmetric rank-k update gives both A^T A and A^T V.
    const auto block = std::min<std::size_t>(grid.size(), 1024);
    std::vector<double> panel(block * dim);
    for (std::size_t start = 0; start < grid.size(); start += block)
    {
        const int count = static_cast<int>(std::min(block, grid.size() - start));
        bool invalid = false;
#pragma omp parallel for schedule(static) if (count * n >= 32768) reduction(|| : invalid)
        for (int k = 0; k < count; ++k)
        {
            const auto& p = grid[start + k];
            auto* column = panel.data() + static_cast<std::size_t>(k) * dim;
            if (!inverse_distances(sites, probe(p[0]), probe(p[1]), probe(p[2]), column))
                invalid = true;
            column[n] = v[start + k];
        }
        if (invalid)
            throw std::invalid_argument("RESP requires finite, positive probe-site distances");
        if (need_gram)
            linalg::internal::syrk_lower('N', dim, count, 1., panel.data(), dim, 1., gram.data(), dim);
    }

    return gram;
}

// Only exempt charges can vary along a null direction. Append the
// total-charge row to their probe matrix A, giving Gram A^T A + m m^T for group multiplicities m.
// LU alone can accept a roundoff-sized pivot in a singular system.
void require_independent(const std::vector<double>& gram, std::size_t dim, const std::vector<int>& exempt,
                         std::size_t probes)
{
    const auto h = exempt.size();
    if (h <= 1)
        return;
    if (probes < h - 1)
        throw std::runtime_error("Singular RESP system");
    xt::xtensor<double, 2> constrained({h, h});
    for (std::size_t i = 0; i < h; ++i)
    {
        const auto offset = static_cast<std::size_t>(exempt[i]) * dim;
        for (std::size_t j = i; j < h; ++j)
        {
            constrained(j, i) = constrained(i, j) =
                gram[offset + exempt[j]] + gram[offset + dim - 1] * gram[(dim - 1) * dim + exempt[j]];
        }
    }
    const auto eigenvalues = xt::linalg::eigvalsh(constrained);
    const double tolerance = (probes + 1) * std::numeric_limits<double>::epsilon() * eigenvalues(h - 1);
    if (eigenvalues(0) <= tolerance)
        throw std::runtime_error("Singular RESP system");
}

// One group index per site, or -1 for a frozen site.
struct ChargeMap
{
    std::vector<int> group;
    int groups = 0;
    double target;

    ChargeMap(std::span<const int> labels, std::span<const int> frozen, std::span<const double> seed, double total)
        : group(seed.size(), -1), target(total)
    {
        const int n = static_cast<int>(seed.size());
        std::map<int, int> first;
        for (int i = 0; i < n; ++i)
        {
            const int label = labels.empty() ? 0 : labels[i];
            const int fixed = frozen.empty() ? 0 : frozen[i];
            if (label < 0 || (fixed != 0 && fixed != 1))
                throw std::invalid_argument("Supply nonnegative resp group labels and binary frozen flags");
            if (fixed)
                target -= seed[i];
            if (label > 0)
            {
                const auto [it, inserted] = first.emplace(label, i);
                if (!inserted)
                {
                    const int j = it->second;
                    if (fixed != frozen[j] || (fixed && seed[i] != seed[j]))
                        throw std::invalid_argument("Each resp group must be free or frozen at one common charge");
                    group[i] = group[j];
                    continue;
                }
            }
            if (!fixed)
                group[i] = groups++;
        }
    }
};

// Bayly et al., J. Phys. Chem. 97 (1993), 10269. With q = P x + f,
// each free row of P selects one group. Project the atom Gram once per
// stage in O(N²), then factor only the group system on each update.
std::vector<double> solve_stage(const std::vector<double>& gram, std::size_t probes, double total,
                                const std::vector<bool>& eligible, double weight, std::vector<double> seed,
                                std::span<const int> labels = {}, std::span<const int> frozen = {})
{
    const int n = static_cast<int>(seed.size());
    const auto [group, groups, target] = ChargeMap(labels, frozen, seed, total);
    if (!groups)
    {
        if (std::abs(target) > 1e-10)
            throw std::invalid_argument("Frozen RESP charges must sum to the molecular charge");
        return seed;
    }

    const std::size_t dim = groups + 1;
    const std::size_t stride = n + 1;
    std::vector<double> base(dim * dim);
    std::vector<double> linear(dim);
    std::vector<double> weights(groups);
    std::vector<double> harmonic(groups);
    linear.back() = target;
    for (int i = 0; i < n; ++i)
    {
        const int g = group[i];
        if (g < 0)
            continue;
        const auto offset = g * dim;
        base[offset + groups] += 1.;
        base[groups * dim + g] += 1.;
        if (eligible[i])
        {
            weights[g] += weight;
            harmonic[g] += weight * seed[i];
        }
        linear[g] += gram[i * stride + n];
        // Read both halves from lower storage, even when two atoms
        // contribute to the same reduced diagonal.
        for (int j = 0; j < n; ++j)
        {
            const double entry = gram[std::min(i, j) * stride + std::max(i, j)];
            if (group[j] < 0)
            {
                linear[g] -= entry * seed[j];
            }
            else
            {
                base[offset + group[j]] += entry;
            }
        }
    }
    std::vector<int> exempt;
    for (int g = 0; g < groups; ++g)
    {
        if (weights[g] == 0.)
            exempt.push_back(g);
    }
    require_independent(base, dim, exempt, probes);
    // In a two-stage fit tiny positive weights affect only the initial harmonic solve.
    const bool nonlinear = exempt.size() < weights.size() && (labels.empty() || weight > 1e-11);

    std::vector<double> kkt(base.size());
    std::vector<double> rhs(dim);
    std::vector<double> x(groups);
    const int order = groups + 1;
    std::vector<xt::blas_index_t> pivots(dim);
    for (int iteration = 0; iteration <= 24; ++iteration)
    {
        kkt = base;
        rhs = linear;
        for (int g = 0; g < groups; ++g)
        {
            kkt[g * dim + g] += iteration == 0 ? weights[g] : weights[g] / std::sqrt(x[g] * x[g] + .01);
            if (iteration == 0)
                rhs[g] += harmonic[g];
        }
        if (cxxlapack::gesv<xt::blas_index_t>(order, 1, kkt.data(), order, pivots.data(), rhs.data(), order) != 0)
            throw std::runtime_error("Singular RESP system");
        double delta2 = 0.;
        double sum = 0.;
        for (int g = 0; g < groups; ++g)
        {
            const double m = base[g * dim + groups];
            const double diff = rhs[g] - x[g];
            delta2 += m * diff * diff;
            x[g] = rhs[g];
            sum += m * x[g];
        }
        if (!std::isfinite(sum) || std::abs(sum - target) > 1e-10)
            throw std::runtime_error("RESP failed the total charge constraint");
        if (!nonlinear || (iteration > 1 && std::sqrt(delta2) / n < 1e-6))
        {
            for (int i = 0; i < n; ++i)
            {
                if (group[i] >= 0)
                    seed[i] = x[group[i]];
            }
            return seed;
        }
    }
    throw std::runtime_error("RESP did not converge in 24 iterations");
}
} // namespace

RESPCharges::RESPCharges(double qwt, bool ihfree) : qwt_(qwt), ihfree_(ihfree)
{
    if (!std::isfinite(qwt) || qwt < 0)
        throw std::invalid_argument("RESP requires finite nonnegative qwt");
}

std::vector<double> RESPCharges::fit_potential(const std::vector<double>& values,
                                               const std::vector<std::array<double, 3>>& grid, const Frame& frame,
                                               double q_tot, std::optional<units::Unit> potential_unit,
                                               std::optional<units::Unit> grid_unit) const
{
    return fit(values, grid, frame, q_tot, std::nullopt, potential_unit, grid_unit).first;
}

std::pair<std::vector<double>, std::vector<double>> RESPCharges::fit_two_stage(
    const std::vector<double>& values, const std::vector<std::array<double, 3>>& grid, const Frame& frame, double q_tot,
    double second_qwt, std::optional<units::Unit> potential_unit, std::optional<units::Unit> grid_unit) const
{
    if (!std::isfinite(second_qwt) || second_qwt < 0.)
        throw std::invalid_argument("RESP requires finite nonnegative second_qwt");
    return fit(values, grid, frame, q_tot, second_qwt, potential_unit, grid_unit);
}

std::pair<std::vector<double>, std::vector<double>> RESPCharges::fit(const std::vector<double>& values,
                                                                     const std::vector<std::array<double, 3>>& grid,
                                                                     const Frame& frame, double q_tot,
                                                                     std::optional<double> second_qwt,
                                                                     std::optional<units::Unit> potential_unit,
                                                                     std::optional<units::Unit> grid_unit) const
{
    const int n = frame.nlocal();
    if (n == 0 || grid.empty() || values.size() != grid.size())
        throw std::invalid_argument("RESP requires atoms and one potential per probe");

    const auto source = internal::esp_data_units(frame);
    const auto native = units::PhysicalUnits::from_style("electronic");
    const units::Conversion site(source.length(), native.length());
    const units::Conversion probe(grid_unit.value_or(source.length()), native.length());
    const units::Conversion charge(source.charge(), native.charge());
    const double total = charge(q_tot);
    auto v = values;
    internal::esp_to_atomic_potential(v, frame, source, potential_unit);
    if (!std::isfinite(total) || !std::ranges::all_of(v, [](double x) { return std::isfinite(x); }))
        throw std::invalid_argument("RESP requires finite potentials and total charge");

    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const auto species = frame.span(kAtom_atomic_number);
    Sites sites{std::vector<double>(n), std::vector<double>(n), std::vector<double>(n)};
    std::vector<bool> eligible(n);
    bool need_gram = second_qwt.has_value();
    for (int i = 0; i < n; ++i)
    {
        if (species[i] < 1 || species[i] > 118)
            throw std::invalid_argument("RESP requires atoms.atomic_number in 1..118");
        sites.x[i] = site(x[i]);
        sites.y[i] = site(y[i]);
        sites.z[i] = site(z[i]);
        eligible[i] = !ihfree_ || species[i] != 1;
        need_gram = need_gram || (eligible[i] && qwt_ > 0.);
    }
    const auto gram = probe_gram(sites, grid, v, probe, need_gram);
    auto check_total = [total](double sum) {
        if (!std::isfinite(sum) || std::abs(sum - total) > 1e-10)
            throw std::runtime_error("RESP failed the total charge constraint");
    };
    if (!need_gram)
    {
        auto q = MKCharges{}.fit_potential(values, grid, frame, q_tot, potential_unit, grid_unit);
        double sum = 0.;
        for (double qi : q)
            sum += charge(qi);
        check_total(sum);
        return {std::move(q), std::vector<double>{}};
    }

    std::vector<double> seed(n);
    std::vector<double> one;
    std::vector<double> two;
    if (second_qwt)
    {
        if (!frame.blocks.contains("resp") || frame.block("resp").rows() != n ||
            frame.block("resp").columns().size() != 4)
            throw std::invalid_argument("Supply a resp block with four columns in atom order");
        const auto column = [&](ColKey<int> key) {
            if (!frame.has(key.block, key.key) || frame.block(key.block).unset(key.key) || frame.span(key).cols() != 1)
                throw std::invalid_argument("Supply scalar int32 resp group_1, frozen_1, group_2 and frozen_2");
            return std::span<const int>{frame.span(key).data(), static_cast<std::size_t>(n)};
        };
        const auto fixed = column(frozen_1);
        if (frame.has("atoms", "charge") && !frame.block("atoms").unset("charge"))
        {
            const auto supplied = frame.span(kAtom_charge);
            for (int i = 0; i < n; ++i)
            {
                seed[i] = charge(supplied[i]);
                if (!std::isfinite(seed[i]))
                    throw std::invalid_argument("Supply finite atoms.charge for RESP");
            }
        }
        else if (std::ranges::find(fixed, 1) != fixed.end())
        {
            throw std::invalid_argument("Supply atoms.charge for first-stage frozen sites");
        }
        one = solve_stage(gram, grid.size(), total, eligible, qwt_, std::move(seed), column(group_1), fixed);
        seed = one;
        // Round the actual binary value to six decimal places in e. Scaling
        // by 1e6 first could round twice at a half-way boundary.
        for (double& qi : seed)
        {
            char buffer[336];
            const auto end = std::to_chars(std::begin(buffer), std::end(buffer), qi, std::chars_format::fixed, 6);
            if (end.ec != std::errc{} || std::from_chars(buffer, end.ptr, qi).ec != std::errc{})
                throw std::runtime_error("Cannot round RESP seed");
        }
        two = solve_stage(gram, grid.size(), total, eligible, *second_qwt, std::move(seed), column(group_2),
                          column(frozen_2));
    }
    else
    {
        one = solve_stage(gram, grid.size(), total, eligible, qwt_, std::move(seed));
    }

    for (auto* result : {&one, &two})
    {
        if (result->empty())
            continue;
        check_total(std::accumulate(result->begin(), result->end(), 0.));
        for (double& qi : *result)
            qi = charge.inverse(qi);
    }
    return {std::move(one), std::move(two)};
}
} // namespace ATV::cpu
