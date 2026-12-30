#pragma once

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/cpu/replica/replica_set.h"

namespace ATV::cpu::path::internal
{

void validate_ladder(const std::vector<double>& temperatures, double dt, BigInt steps_per_exchange);
void validate_thermostat_tau(double tau);

double exchange_probability(double kb, double ti, double tj, double ui, double uj);
void swap_replicas(Frame& left, Frame& right, double ti, double tj);
void collapse_cold(ReplicaSet& band, const IdentityReplication& expansion, Frame& out);

// Draw once per edge, including certain exchanges, to keep streams reproducible.
template <class Draw>
void exchange_round(ReplicaSet& band, double kb, bool even, Draw draw, BigInt& attempts, BigInt& accepts,
                    std::vector<int>& assignment)
{
    // Validate even unpaired slots before any draws or state changes.
    for (int i = 0; i < band.size(); ++i)
    {
        const auto& meta = band.frame(i).meta;
        if (!std::isfinite(meta.get(kEnergy)) || !std::isfinite(meta.get(kKinetic)))
        {
            throw std::runtime_error("Remd: nonfinite replica energy; check "
                                     "the geometry and timestep");
        }
    }
    for (int i = even ? 0 : 1; i + 1 < band.size(); i += 2)
    {
        auto& left = band.frame(i);
        auto& right = band.frame(i + 1);
        const double ti = band.parameter(i);
        const double tj = band.parameter(i + 1);
        const double p = exchange_probability(kb, ti, tj, left.meta.get(kEnergy), right.meta.get(kEnergy));
        ++attempts;
        if (draw(i) < p)
        {
            swap_replicas(left, right, ti, tj);
            // A' = A composed with the accepted slot transposition.
            std::swap(assignment[i], assignment[i + 1]);
            ++accepts;
        }
    }
}
} // namespace ATV::cpu::path::internal
