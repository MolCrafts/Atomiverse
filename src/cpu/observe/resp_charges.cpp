#include "atomiverse/cpu/observe/resp_charges.h"

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/observe/esp_charges.h"
#include "atomiverse/cpu/observe/internal/esp_units.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <xsimd/xsimd.hpp>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu
{
namespace
{
// Atomic positions [Bohr], one array per axis.
struct Sites
{
    std::vector<double> x, y, z;
};

// Inverse distances [1/Å] from one probe to every site. False when a distance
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

// Only exempt charges can vary along a null direction. Append the
// total-charge row to their probe matrix A, giving Gram A^T A + 11^T.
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
            constrained(j, i) = constrained(i, j) = gram[offset + exempt[j]] + 1.;
    }
    const auto eigenvalues = xt::linalg::eigvalsh(constrained);
    const double tolerance = (probes + 1) * std::numeric_limits<double>::epsilon() * eigenvalues(h - 1);
    if (eigenvalues(0) <= tolerance)
        throw std::runtime_error("Singular RESP system");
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
    std::vector<double> weights(n);
    std::vector<int> exempt;
    for (int i = 0; i < n; ++i)
    {
        if (species[i] < 1 || species[i] > 118)
            throw std::invalid_argument("RESP requires atoms.atomic_number in 1..118");
        sites.x[i] = site(x[i]);
        sites.y[i] = site(y[i]);
        sites.z[i] = site(z[i]);
        weights[i] = ihfree_ && species[i] == 1 ? 0. : qwt_;
        if (weights[i] == 0.)
            exempt.push_back(i);
    }
    const bool restrained = exempt.size() < weights.size();
    const int dim = n + 1;
    const std::size_t size = static_cast<std::size_t>(dim) * dim;
    std::vector<double> gram(restrained ? size : 0);
    // Each column of the panel holds [1/r_1, ..., 1/r_n, V] for one probe.
    // One symmetric rank-k update gives both A^T A and A^T V.
    const auto block = std::min<std::size_t>(grid.size(), 2048);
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
        if (restrained)
            linalg::internal::syrk_lower('N', dim, count, 1., panel.data(), dim, 1., gram.data(), dim);
    }

    auto check_total = [total](double sum) {
        if (!std::isfinite(sum) || std::abs(sum - total) > 1e-10)
            throw std::runtime_error("RESP failed the total charge constraint");
    };
    if (!restrained)
    {
        auto q = MKCharges{}.fit_potential(values, grid, frame, q_tot, potential_unit, grid_unit);
        double sum = 0.;
        for (double qi : q)
            sum += charge(qi);
        check_total(sum);
        return q;
    }

    require_independent(gram, dim, exempt, grid.size());

    // Restrained normal equations with an exact zero in the multiplier
    // corner. Keep the unmodified lower triangle across solves.
    std::vector<double> kkt(size);
    std::vector<double> rhs(dim);
    std::vector<double> q(n);
    std::vector<xt::blas_index_t> pivots(dim);
    for (int iteration = 0; iteration <= 24; ++iteration)
    {
        for (int i = 0; i < n; ++i)
        {
            const auto offset = static_cast<std::size_t>(i) * dim;
            for (int j = i; j < n; ++j)
                kkt[offset + j] = kkt[static_cast<std::size_t>(j) * dim + i] = gram[offset + j];
            kkt[offset + i] += iteration == 0 ? weights[i] : weights[i] / std::sqrt(q[i] * q[i] + .01);
            kkt[offset + n] = kkt[size - dim + i] = 1.;
            rhs[i] = gram[offset + n];
        }
        kkt.back() = 0.;
        rhs.back() = total;
        if (cxxlapack::gesv<xt::blas_index_t>(dim, 1, kkt.data(), dim, pivots.data(), rhs.data(), dim) != 0)
            throw std::runtime_error("Singular RESP system");
        double delta2 = 0;
        for (int i = 0; i < n; ++i)
        {
            const double diff = rhs[i] - q[i];
            delta2 += diff * diff;
            q[i] = rhs[i];
        }
        check_total(std::accumulate(q.begin(), q.end(), 0.));
        if (iteration > 1 && std::sqrt(delta2) / n < 1e-6)
        {
            for (double& qi : q)
                qi = charge.inverse(qi);
            return q;
        }
    }
    throw std::runtime_error("RESP did not converge in 24 iterations");
}
} // namespace ATV::cpu
