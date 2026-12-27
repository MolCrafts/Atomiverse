#pragma once

#include "atomiverse/cpu/path/hremd.h"
#include <cmath>

namespace ATV::cpu::path::internal {
void swap_configurations(Frame& fi, Frame& fj);

// Empty for aligned rows. Otherwise validate the permutation on a copy,
// keeping the live replica's MD row layout intact.
std::vector<Replica> ordered_output(const ReplicaSet& band, const Frame& out);

template <class Draw, class Refresh>
void hremd_exchange_round(ReplicaSet& band, double beta, bool even,
                          HRemd::EnergyFn energy, void* user, Draw draw,
                          Refresh refresh, int& attempts, int& accepts,
                          bool final_round) {
    bool refresh_output = final_round;
    auto publish = [&](int slot, double potential) {
        auto& f = band.frame(slot);
        refresh(slot, f);
        auto& m = f.meta;
        m.get(kEnergy) = potential;
        m.get(kConserved) =
            potential + m.get(kKinetic) + m.get(kThermostatEnergy);
    };
    for (int i = even ? 0 : 1; i + 1 < band.size(); i += 2) {
        ++attempts;
        auto& fi = band.frame(i);
        auto& fj = band.frame(i + 1);
        const double li = band.parameter(i), lj = band.parameter(i + 1);
        const double Ui_xi = energy(fi, li, user);
        const double Uj_xj = energy(fj, lj, user);
        const double Ui_xj = energy(fj, li, user);
        const double Uj_xi = energy(fi, lj, user);
        const double arg = -beta * ((Ui_xj + Uj_xi) - (Ui_xi + Uj_xj));
        if (draw() < (arg >= 0 ? 1.0 : std::exp(arg))) {
            swap_configurations(fi, fj);
            // Re-evaluate each slot on its incoming coordinates and velocities.
            // The CSVR heat belongs to the bath and stays in that slot.
            publish(i, Ui_xj);
            publish(i + 1, Uj_xi);
            if (i == 0)
                refresh_output = false;
            ++accepts;
        }
    }
    // MD measures kinetic energy before CSVR rescales velocities. A rejected
    // or unpaired slot zero still needs the post-CSVR tensor on return.
    if (refresh_output)
        publish(0, band.frame(0).meta.get(kEnergy));
}
} // namespace ATV::cpu::path::internal
