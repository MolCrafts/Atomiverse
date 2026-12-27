// Print each non-null proposal before MC commits or rolls it back.
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/montecarlo/polymer_moves.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include <iomanip>
#include <iostream>
#include <random>
using namespace ATV;
namespace {
struct Trace : cpu::Metropolis {
    using Metropolis::Metropolis;
    Outcome after_stages(const cpu::LoopState& s) override {
        const auto verdict = Metropolis::after_stages(s);
        const auto& txn = *s.runtime.mc.proposal;
        if (!txn.connectivity_changed)
            return verdict;
        auto& f = s.frame;
        const auto& index = f.meta.get(cpu::kTagIndex);
        std::cout << "trial " << (verdict == Outcome::Commit) << " "
                  << txn.require_log_proposal_ratio() << " "
                  << f.meta.get(kEnergy);
        for (int i = 0; i < f.nlocal(); ++i)
            std::cout << " " << f.span(kAtom_x)[i] << " " << f.span(kAtom_y)[i]
                      << " " << f.span(kAtom_z)[i];
        for (int i = 0; i < f.nlocal(); ++i)
            for (int j = 0; j < f.span(kAtom_num_bond)[i]; ++j)
                std::cout << " " << i << " "
                          << index.at(f.span(kAtom_bond_atom)(i, j));
        for (int i = 0; i < f.nlocal(); ++i)
            if (f.span(kAtom_num_angle)[i])
                std::cout << " " << index.at(f.span(kAtom_angle_atom)(i, 0))
                          << " " << i << " "
                          << index.at(f.span(kAtom_angle_atom)(i, 1));
        std::cout << '\n';
        return verdict;
    }
};
} // namespace
int main() {
    std::cout << std::setprecision(17);
    cpu::Frame f(5);
    f.box = cpu::Box::cubic(30);
    const TagInt tags[] = {41, 17, 81, 6, 53};
    const double xyz[][3] = {
        {29.8, 5, 6}, {0.7, 5, 6}, {1.4, 6, 6}, {8, 29.7, 6}, {9, 29.4, 6}};
    for (int i = 0; i < 5; ++i) {
        f.span(kAtom_tag)[i] = tags[i];
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_x)[i] = xyz[i][0];
        f.span(kAtom_y)[i] = xyz[i][1];
        f.span(kAtom_z)[i] = xyz[i][2];
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, 5);
    f.add_bond(41, 17, 0);
    f.add_bond(17, 81, 0);
    f.add_bond(6, 53, 0);
    f.add_angle(41, 17, 81, 0);
    f.build_special_list();
    std::mt19937_64 acceptance(98);
    cpu::mc::MC mc(1., 191);
    mc.set_units("lj");
    mc.set_mover(cpu::mc::GeneralizedReptationMove(1.));
    mc.set_evaluator(cpu::BondHarmonic({0.5}, {0.8}));
    mc.set_evaluator(cpu::AngleHarmonic({0.4}, {2.1}));
    mc.set_outcome(Trace(1., acceptance));
    mc.build();
    mc.run(f, 100);
}
