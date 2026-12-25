// Zero-weight control for the weighted CHARMM LAMMPS deck.
#include <cstdio>
#include <numbers>
#include <vector>

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/dihedral_charmm.h"
#include "atomiverse/cpu/potentials/pair_coul_cut.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

using namespace ATV;

int main() {
    constexpr double xyz[][3] = {
        {23, 4, 4},       {0, 5, 4.25},         {1.25, 5.25, 5},
        {2.5, 4.5, 4.75}, {1.5, 3.25, 4.5},     {0, 3, 3.75},
        {10, 10, 10},     {11.25, 10.5, 10.25}, {2.25, 6, 5.5}};
    constexpr double charges[] = {.75,  -.25, .125, -.5, .375,
                                  -.75, .25,  -.25, .25};
    cpu::Frame frame(9);
    frame.box = cpu::Box::cubic(24);
    for (int i = 0; i < 9; ++i) {
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_type)[i] = i == 8 ? 2 : 1 + i % 2;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_charge)[i] = charges[i];
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    frame.rebuild_tag_index(0, 9);
    for (int i = 0; i < 6; ++i)
        frame.add_bond(i, (i + 1) % 6, 0);
    frame.add_bond(2, 8, 0);
    frame.build_special_list();
    frame.add_dihedral(0, 1, 2, 3, 0);

    cpu::Evaluate eval;
    eval.set_units("lj");
    eval.set_neighbor(cpu::md::NeighborList<>{3, .5});
    eval.set_evaluator(
        cpu::PairLJCut({{1, 1, .2, 1}, {2, 2, .8, 1.2}, {1, 2, .3, 1.05}}, 3)
            .set_energy_shift(false)
            .set_special_bonds(0, 0, 0));
    eval.set_evaluator(cpu::PairCoulCut(3).set_special_bonds(0, 0, 0));
    eval.set_evaluator(
        cpu::DihedralCharmm({1.5}, {3}, {37 * std::numbers::pi / 180}));
    eval.build();
    eval.run(frame);

    std::vector<int> order(9);
    for (int i = 0; i < 9; ++i)
        order.at(frame.span(kAtom_tag)[i]) = i;
    std::printf(
        R"({"case":"zero","pe":%.17g,"pair":%.17g,"edihed":%.17g,"force":[)",
        frame.meta.get(kEnergy), frame.meta.get(kEnergyPair),
        frame.meta.get(kEnergyDihedral));
    for (int i : order)
        std::printf("%s%.17g,%.17g,%.17g", i == order.front() ? "" : ",",
                    frame.span(kAtom_fx)[i], frame.span(kAtom_fy)[i],
                    frame.span(kAtom_fz)[i]);
    std::printf("],\"virial\":[");
    for (int k = 0; k < 6; ++k)
        std::printf("%s%.17g", k ? "," : "", frame.meta.get(kStress)[k]);
    std::puts("]}");
}
