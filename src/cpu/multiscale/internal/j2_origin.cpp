/// @file cpu/multiscale/internal/j2_origin.cpp
#include "atomiverse/cpu/multiscale/internal/j2_origin.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

#include "atomiverse/cpu/finite_element/element.h"

#include "compensated_sum.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{
constexpr double kRoundoff = 128 * std::numeric_limits<double>::epsilon();

// Evaluate u^T K u / 2 independently of the return. Use squared normal differences and
// engineering shears to avoid cancellation in the deviatoric energy near a dilation.
long double density(const std::array<Vec3, 8>& u, std::span<const Vec3> gradient, double bulk, double shear)
{
    CompensatedSum trace;
    std::array<double, 3> normal{};
    long double deviator = 0;
    for (int i = 0; i < 3; ++i)
    {
        const int j = (i + 1) % 3;
        CompensatedSum diagonal;
        CompensatedSum gamma;
        for (int a = 1; a < 8; ++a)
        {
            const long double du = static_cast<long double>(u[a][i]) - u[0][i];
            diagonal.add_product(du, gradient[a][i]);
            gamma.add_product(du, gradient[a][j]);
            gamma.add_product(static_cast<long double>(u[a][j]) - u[0][j], gradient[a][i]);
        }
        normal[i] = diagonal.value();
        trace.add(normal[i]);
        const long double strain = gamma.value();
        deviator += strain * strain / 2;
    }
    for (int i = 0; i < 3; ++i)
    {
        const long double difference = static_cast<long double>(normal[i]) - normal[(i + 1) % 3];
        deviator += difference * difference / 3;
    }
    const long double dilation = trace.value();
    return 0.5L * bulk * dilation * dilation + shear * deviator;
}

// The scale of a difference includes both operands, even for equal potentials.
double resolved_heat(double heat, double scale)
{
    if (!(heat > std::max(1e-9, kRoundoff * scale)))
        throw std::invalid_argument("J2Origin: nonpositive or unresolved heat reservoir");
    return heat;
}

// An intermediate long double can round to the midpoint between doubles.
// Compare the full expansion with both midpoints before testing a heat floor.
double rounded_reservoir(const CompensatedSum& heat)
{
    const double estimate = heat.value();
    if (estimate <= 0)
        return estimate;
    for (double toward : {0., std::numeric_limits<double>::max()})
    {
        const double adjacent = std::nextafter(estimate, toward);
        CompensatedSum distance;
        distance.add(heat, 1);
        distance.add(-estimate);
        distance.add(0.5L * (estimate - adjacent));
        const double side = distance.value();
        if ((side > 0 && adjacent > estimate) || (side < 0 && adjacent < estimate))
            return adjacent;
    }
    return estimate;
}
} // namespace

J2Origin::J2Origin(std::span<const Vec3> nodes, std::span<const std::array<int, 8>> cells, double young, double poisson,
                   double yield, double hardening)
    : material_(young, poisson, yield, hardening), bulk_(young / (3 * (1 - 2 * poisson))),
      shear_(young / (2 * (1 + poisson))), hardening_(hardening), nodes_(nodes.begin(), nodes.end()),
      cells_(cells.begin(), cells.end())
{
    if (cells.empty())
        throw std::invalid_argument("J2Origin: expected at least one brick");
    std::vector<bool> used(nodes.size());
    std::set<std::array<int, 8>> keys;
    bricks_.reserve(cells.size());
    for (const auto& cell : cells)
    {
        auto key = cell;
        std::ranges::sort(key);
        if (key.front() < 0 || static_cast<std::size_t>(key.back()) >= nodes.size() ||
            std::ranges::adjacent_find(key) != key.end() || !keys.insert(key).second)
            throw std::invalid_argument("J2Origin: invalid or repeated brick");
        std::array<Vec3, 8> position{};
        for (int a = 0; a < 8; ++a)
        {
            position[a] = nodes[cell[a]];
            used[cell[a]] = true;
        }
        bricks_.emplace_back(position);
    }
    if (std::ranges::find(used, false) != used.end())
        throw std::invalid_argument("J2Origin: expected all nodes to belong to a brick");
}

J2Start J2Origin::trial(std::span<const Vec3> displacement, const RemapEnergy& energy,
                        std::span<const double> capacities, InitialFlow mode) const
{
    const auto& p = energy.potential;
    if ((p.rule != Preload::Linear && p.rule != Preload::Objective) ||
        (p.rule == Preload::Linear && p.geometric != 0) || !std::isfinite(p.geometric))
        throw std::invalid_argument("J2Origin: inconsistent preload rule or energy");
    if (displacement.size() != nodes_.size() || capacities.size() != nodes_.size() ||
        (mode != InitialFlow::Elastic && mode != InitialFlow::Return) ||
        !(energy.atom_kinetic >= 0 && energy.node_kinetic >= 0))
        throw std::invalid_argument("J2Origin: invalid projection inputs");
    CompensatedSum capacity;
    for (double c : capacities)
    {
        if (!(c > 0))
            throw std::invalid_argument("J2Origin: expected positive heat capacities including supports");
        capacity.add(c);
    }
    const double total = capacity.value();

    J2Start start{};
    start.cells.reserve(cells_.size());
    const fem::LinearHexahedron hex;
    CompensatedSum elastic;
    CompensatedSum stored;
    CompensatedSum dissipation;
    CompensatedSum drop;
    bool yielded = false;
    for (std::size_t b = 0; b < cells_.size(); ++b)
    {
        const auto& cell = cells_[b];
        std::array<Vec3, 8> u{};
        std::array<Vec3, 8> position{};
        for (int a = 0; a < 8; ++a)
        {
            u[a] = displacement[cell[a]];
            position[a] = nodes_[cell[a]] - nodes_[cell[0]];
        }
        const auto& response = start.cells.emplace_back(bricks_[b].trial(material_, {}, u, {}, 1));
        stored.add(response.energy.elastic);
        stored.add(response.energy.hardening);
        dissipation.add(response.energy.yield_loss);

        std::size_t q = 0;
        const auto integrate = [&](std::span<const Vec3> gradient, double volume) {
            const long double alpha = response.points[q++].history.alpha;
            yielded = yielded || alpha > 0;
            elastic.add_product(volume, density(u, gradient, bulk_, shear_));
            drop.add_product(volume, 0.5L * (3.L * shear_ + hardening_) * alpha * alpha);
        };
        if (!fem::integrate(hex, position, integrate))
            throw std::invalid_argument("J2Origin: invalid quadrature geometry");
    }
    if (yielded && mode == InitialFlow::Elastic)
        throw std::invalid_argument("J2Origin: projected strain requires plastic flow");
    start.elastic = elastic.value();
    start.stored = stored.value();
    start.dissipation = dissipation.value();

    CompensatedSum heat;
    CompensatedSum scale;
    for (double term : {energy.atom_kinetic, -energy.node_kinetic, p.original, -p.mapped, p.lower, -p.reference,
                        p.preload_work, -start.elastic})
    {
        heat.add(term);
        scale.add(std::abs(term));
    }
    const bool objective = p.rule == Preload::Objective;
    start.projected_heat = resolved_heat(objective ? rounded_reservoir(heat) : heat.value(), scale.value());

    // One artificial increment from zero: U_trial - U_stored - D = integral (3G + H) alpha^2 / 2.
    CompensatedSum correction;
    correction.add(start.elastic);
    correction.add(-start.stored);
    correction.add(-start.dissipation);
    // Near first yield, subtracting the rounded totals can reverse the
    // sign of the small release. Integrate it before rounding instead.
    const double release = drop.value();
    if (!(std::abs(release - correction.value()) < 1e-10))
        throw std::invalid_argument("J2Origin: inconsistent virgin return energy");

    CompensatedSum final_scale;
    for (double term : {start.projected_heat, start.elastic, start.stored, start.dissipation})
        final_scale.add(term);
    if (objective)
    {
        heat.add(drop, 1);
        const double returned = resolved_heat(rounded_reservoir(heat), final_scale.value());
        heat.add(-p.geometric);
        start.heat = resolved_heat(rounded_reservoir(heat), returned + std::abs(p.geometric));
    }
    else
    {
        start.heat = resolved_heat(start.projected_heat + (yielded ? release : 0.), final_scale.value());
    }
    start.temperature = start.heat / total;
    if (!(start.temperature > 0 && std::isfinite(start.temperature) &&
          std::abs(start.temperature * total - start.heat) <= kRoundoff * start.heat))
        throw std::invalid_argument("J2Origin: unresolved initial temperature");
    return start;
}

} // namespace ATV::cpu::multiscale::internal
