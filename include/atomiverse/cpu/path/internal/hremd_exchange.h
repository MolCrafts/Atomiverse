#pragma once

#include "atomiverse/cpu/path/hremd.h"
#include <cmath>

namespace ATV::cpu::path::internal
{
void swap_configurations(Frame& fi, Frame& fj);
// REST2 has already matched both replicas by tag.
void swap_configurations(Frame& fi, Frame& fj, const TagIndex& row_of_j);

// Empty for aligned rows. Otherwise validate the permutation on a copy,
// keeping the live replica's MD row layout intact.
std::vector<Replica> ordered_output(const ReplicaSet& band, const Frame& frame);

inline double exchange_probability(double beta, double delta)
{
    const double arg = -beta * delta;
    return arg >= 0 ? 1.0 : std::exp(arg);
}

struct Proposal
{
    double ui_x, uj_y, ui_y, uj_x, delta;

    static Proposal from_callback(int i, const Frame& x, const Frame& y, const std::vector<double>& lambdas,
                                  HRemd::EnergyFn energy, void* user)
    {
        const double li = lambdas[i];
        const double lj = lambdas[i + 1];
        const double ui_x = energy(x, li, user);
        const double uj_y = energy(y, lj, user);
        const double ui_y = energy(y, li, user);
        const double uj_x = energy(x, lj, user);
        return {ui_x, uj_y, ui_y, uj_x, (ui_y + uj_x) - (ui_x + uj_y)};
    }

    [[nodiscard]] HRemd::Decision decide(int left, double beta, double draw) const
    {
        const double log_ratio = -beta * delta;
        if (!(draw >= 0 && draw < 1) || !std::isfinite(log_ratio) || !std::isfinite(ui_x) || !std::isfinite(uj_y) ||
            !std::isfinite(ui_y) || !std::isfinite(uj_x))
            throw std::invalid_argument("HRemd: require finite proposal energies, log ratio and draw in [0,1)");
        const double probability = exchange_probability(beta, delta);
        return {left, left + 1, ui_x, uj_y, ui_y, uj_x, log_ratio, probability, draw, draw < probability};
    }
};

template <class Propose, class Draw, class Refresh, class Record>
void hremd_exchange_round(ReplicaSet& band, double beta, bool even, Propose propose, Draw draw, Refresh refresh,
                          Record record)
{
    for (int i = even ? 0 : 1; i + 1 < band.size(); i += 2)
    {
        auto& fi = band.frame(i);
        auto& fj = band.frame(i + 1);
        const auto decision = propose(i, std::as_const(fi), std::as_const(fj)).decide(i, beta, draw());
        if (decision.accepted)
        {
            swap_configurations(fi, fj);
            // The CSVR heat belongs to the bath and stays in that slot.
            refresh(i, fi);
            refresh(i + 1, fj);
            fi.meta.get(kEnergy) = decision.ui_y;
            fj.meta.get(kEnergy) = decision.uj_x;
            for (auto* f : {&fi, &fj})
            {
                auto& m = f->meta;
                m.get(kConserved) = m.get(kEnergy) + m.get(kKinetic) + m.get(kThermostatEnergy);
            }
        }
        record(decision);
    }
}
} // namespace ATV::cpu::path::internal
