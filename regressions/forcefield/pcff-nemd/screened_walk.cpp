// Public Evaluate replay of tools/lammps_oracle/inputs/screened_walk.
// Compile as C++ for CPU or as CUDA with SCREENED_CUDA for GPU.
#include <array>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#ifdef SCREENED_CUDA
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/longrange/ewald.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/class2/pair_lj_class2_coul_long.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut_coul_long.cuh"
namespace backend = ATV::cuda;
using List = ATV::cuda::NeighborList;
#else
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/class2/pair_lj_class2_coul_long.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_coul_long.h"
namespace backend = ATV::cpu;
using List = ATV::cpu::md::NeighborList<>;
#endif

using namespace ATV;

int main(int argc, char** argv) {
    constexpr double xyz[][3] = {{4, 4, 4},
                                 {5.125, 4.5, 4.375},
                                 {5.75, 5.625, 5.25},
                                 {6.25, 6.25, 6.125}};
    constexpr double q[] = {0.003, -0.002, 0.002, -0.003};
    constexpr double alpha = 0.32, cutoff = 7;
    // Include exactly the integer reciprocal vectors with |m|² <= 8².
    const double accuracy =
        std::exp(-64.5 * std::pow(std::numbers::pi / (16 * alpha), 2));
    const std::vector<LJTypeCoeff> rows{{0, 0, 1, 1}};
    using Weights = std::array<double, 3>;
    constexpr Weights ordinary{1, 1, 1};
    for (bool class2 : {false, true}) {
        for (bool scaled : {false, true}) {
            cpu::Frame f(4);
            f.box = cpu::Box::cubic(16);
            for (int i = 0; i < 4; ++i) {
                f.span(kAtom_tag)[i] = i;
                f.span(kAtom_type)[i] = 0;
                f.span(kAtom_mass)[i] = 1;
                f.span(kAtom_charge)[i] = q[i];
                f.span(kAtom_x)[i] = xyz[i][0];
                f.span(kAtom_y)[i] = xyz[i][1];
                f.span(kAtom_z)[i] = xyz[i][2];
            }
            f.rebuild_tag_index(0, 4);
            for (int i = 0; i < 3; ++i)
                f.add_bond(i, i + 1, 0);
            f.build_special_list();

            const auto lj = scaled ? Weights{0.25, 0.5, 0.75} : ordinary;
            const auto coul = scaled ? Weights{0.875, 0.625, 0.375} : ordinary;
            backend::Evaluate eval;
            eval.set_units("lj");
            eval.set_neighbor(List{cutoff, 0.5});
            if (class2) {
                eval.set_evaluator(backend::PairLJClass2CoulLong(
                    rows, alpha, cutoff, lj, coul, false));
            } else {
                eval.set_evaluator(
                    backend::PairLJCutCoulLong(rows, alpha, cutoff)
                        .set_special_bonds(lj[0], lj[1], lj[2], coul[0],
                                           coul[1], coul[2])
                        .set_force_switch(argc > 1 ? std::stod(argv[1]) : 0)
                        .set_energy_shift(false));
            }
            eval.set_evaluator(backend::KSpaceEwald(alpha, accuracy));
            eval.build();
            eval.run(f);
            std::array<int, 4> order{};
            for (int i = 0; i < 4; ++i)
                order.at(f.span(kAtom_tag)[i]) = i;
            std::printf("{\"style\":\"lj/%s/coul/"
                        "long\",\"case\":\"%s\",\"values\":[%.17g",
                        class2 ? "class2" : "cut",
                        scaled ? "scaled" : "ordinary", f.meta.get(kEnergy));
            for (int i : order)
                std::printf(",%.17g,%.17g,%.17g", f.span(kAtom_fx)[i],
                            f.span(kAtom_fy)[i], f.span(kAtom_fz)[i]);
            for (int k = 0; k < 6; ++k)
                std::printf(",%.17g", f.meta.get(kStress)[k]);
            std::puts("]}");
        }
    }
}
