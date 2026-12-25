#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#ifdef SCREENED_CUDA
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/longrange/ewald.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut_coul_long.cuh"
namespace backend = ATV::cuda;
using List = ATV::cuda::NeighborList;
#else
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_coul_long.h"
namespace backend = ATV::cpu;
using List = ATV::cpu::md::NeighborList<>;
#endif

using namespace ATV;

// One input row per dimer: cutoff, distance, cross override flag.
int main(int argc, char** argv) {
    const double inner = argc > 1 ? std::stod(argv[1]) : 2;
    const double epsilon = argc > 2 ? std::stod(argv[2]) : 1;
    double cutoff, r;
    int cross;
    while (std::cin >> cutoff >> r >> cross) {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(16);
        for (int i = 0; i < 2; ++i) {
            f.span(kAtom_tag)[i] = i;
            f.span(kAtom_type)[i] = i * cross;
            f.span(kAtom_mass)[i] = 1;
            f.span(kAtom_charge)[i] = 0;
            f.span(kAtom_x)[i] = 4 + i * r / 3;
            f.span(kAtom_y)[i] = 4 + i * r * 2 / 3;
            f.span(kAtom_z)[i] = 4 - i * r * 2 / 3;
        }
        f.rebuild_tag_index(0, 2);
        std::vector<LJTypeCoeff> rows{{0, 0, epsilon, 1, cutoff}};
        if (cross)
            rows = {
                {0, 0, 2, 1, 3}, {1, 1, 1, 2, 5}, {0, 1, epsilon, 1, cutoff}};
        backend::Evaluate eval;
        eval.set_units("lj");
        eval.set_neighbor(List{5, 0.5});
        eval.set_evaluator(backend::PairLJCutCoulLong(rows, 0.32, 3)
                               .set_energy_shift(!cross)
                               .set_force_switch(inner));
        eval.set_evaluator(backend::KSpaceEwald(0.32, 1e-6));
        eval.build();
        eval.run(f);
        std::printf("[%.17g", f.meta.get(kEnergy));
        const int first = f.span(kAtom_tag)[0] == 0 ? 0 : 1;
        for (int i : {first, 1 - first})
            std::printf(",%.17g,%.17g,%.17g", f.span(kAtom_fx)[i],
                        f.span(kAtom_fy)[i], f.span(kAtom_fz)[i]);
        for (int k = 0; k < 6; ++k)
            std::printf(",%.17g", f.meta.get(kStress)[k]);
        std::puts("]");
    }
}
