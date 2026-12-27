#pragma once

#include "atomiverse/cpu/path/hremd.h"
#include <cmath>

namespace ATV::cpu::path::internal {
void swap_configurations(Frame& fi, Frame& fj);

// Empty for aligned rows. Otherwise validate the permutation on a copy,
// keeping the live replica's MD row layout intact.
std::vector<Replica> ordered_output(const ReplicaSet& band, const Frame& out);

template <class Draw>
void hremd_exchange_round(ReplicaSet& band, double beta, bool even,
                          HRemd::EnergyFn energy, void* user, Draw draw,
                          int& attempts, int& accepts) {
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
            // Hamiltonians stay in their slots when coordinates move.
            fi.meta.get(kEnergy) = Ui_xj;
            fj.meta.get(kEnergy) = Uj_xi;
            ++accepts;
        }
    }
}
} // namespace ATV::cpu::path::internal
