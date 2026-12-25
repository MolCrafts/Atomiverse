// Zero-weight control for the weighted CHARMM LAMMPS deck.
#include "deck.h"
#include <numbers>
#include <vector>

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/dihedral_charmm.h"
#include "atomiverse/cpu/potentials/pair_coul_cut.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

using namespace ATV;

int main() {
    cpu::Frame frame(9);
    charmm_deck::populate(frame, false, false);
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

    charmm_deck::print(frame, "zero", nullptr);
}
