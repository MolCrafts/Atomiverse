// Public Evaluate replay of tools/lammps_oracle/inputs/coulomb_special.
#include <cmath>
#include <cstdio>
#include <numbers>
#include <string_view>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#ifdef COULOMB_CUDA
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/longrange/ewald.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/coul_long.cuh"
#include "atomiverse/cuda/potentials/pair_coul_cut.cuh"
namespace backend = ATV::cuda;
using List = ATV::cuda::NeighborList;
#else
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/coul_long.h"
#include "atomiverse/cpu/potentials/pair_coul_cut.h"

namespace backend = ATV::cpu;
using List = ATV::cpu::md::NeighborList<>;
#endif
using namespace ATV;

int main() {
    constexpr double xyz[][3] = {
        {15, 4, 4}, {.125, 4.5, 4.375}, {.75, 5.625, 5.25}, {1.25, 6.25, 6.125},
        {4, 3, 5},  {8, 4, 4},          {6, 4, 4},          {1, 3, 6}};
    constexpr double q[] = {.75, -.5, .5, -.75, .625, -.625, .25, -.25};
    constexpr int bonds[][2] = {{0, 1}, {1, 2}, {2, 3}, {4, 5}, {5, 7}};
    constexpr double alpha = 0.32, cutoff = 7;
    // Place the reciprocal cutoff between squared mode norms 64 and 65.
    const double accuracy =
        std::exp(-64.5 * std::pow(std::numbers::pi / (16 * alpha), 2));
    struct Case {
        std::string_view name;
        double s12, s13, s14;
    };
    constexpr Case cases[] = {
        {"ordinary", 1, 1, 1},      {"s12", 0, 1, 1},
        {"s13", 1, 0, 1},           {"s14", 1, 1, 0},
        {"mixed", .25, .5, .75},    {"zero", 0, 0, 0},
        {"custom", .25, .5, .75},   {"inside", .25, .5, .75},
        {"boundary", .25, .5, .75}, {"outside", .25, .5, .75},
        {"composed", .25, .5, .75}, {"reverse", .25, .5, .75}};
    for (bool screened : {false, true}) {
        for (auto [name, s12, s13, s14] : cases) {
            const bool composed = name == "composed" || name == "reverse";
            const bool edge =
                name == "inside" || name == "outside" || name == "boundary";
            if (screened && (name == "custom" || composed))
                continue;
            backend::Evaluate eval;
            eval.set_units("lj");
            eval.set_neighbor(List{cutoff, .5});
            if (screened) {
                backend::CoulLong pair{alpha, cutoff};
                if (name != "ordinary")
                    pair.set_special_bonds(s12, s13, s14);
                eval.set_evaluator(std::move(pair));
                eval.set_evaluator(backend::KSpaceEwald{alpha, accuracy});
            } else {
                if (name == "reverse")
                    eval.set_evaluator(backend::PairCoulCut{cutoff});
                backend::PairCoulCut pair{cutoff};
                if (name != "ordinary")
                    pair.set_special_bonds(s12, s13, s14);
                if (name == "custom")
                    pair.set_coulomb_constant(.5);
                eval.set_evaluator(std::move(pair));
                if (name == "composed")
                    eval.set_evaluator(backend::PairCoulCut{cutoff});
            }
            eval.build();
            const int n = composed ? 64 : 8;
            cpu::Frame f(n);
            f.box = cpu::Box::cubic(composed ? 32 : 16);
            for (int i = 0; i < n; ++i) {
                const int site = i % 8, cell = i / 8;
                // Match LAMMPS replicate order (x fastest) and wrap before copying.
                const double x = composed ? std::fmod(xyz[site][0] + 1.5, 16.0)
                                          : xyz[site][0];
                f.span(kAtom_tag)[i] = i;
                f.span(kAtom_mass)[i] = 1;
                f.span(kAtom_charge)[i] = q[site];
                f.span(kAtom_x)[i] = x + 16 * (cell % 2);
                f.span(kAtom_y)[i] = xyz[site][1] + 16 * (cell / 2 % 2);
                f.span(kAtom_z)[i] = xyz[site][2] + 16 * (cell / 4);
            }
            f.rebuild_tag_index(0, n);
            for (int offset = 0; offset < n; offset += 8)
                for (auto [i, j] : bonds)
                    f.add_bond(offset + i, offset + j, 0);
            if (edge) {
                f.span(kAtom_x)[6] = name == "inside"    ? 5.999
                                     : name == "outside" ? 6.001
                                                         : 6;
                f.add_bond(0, 3, 0);
                f.add_bond(0, 6, 0);
            }
            f.build_special_list();
            std::vector<int> order(n);
            for (int run = 0; run < (name == "mixed" ? 2 : 1); ++run) {
                if (run) {
                    f.span(kAtom_charge)[order[6]] = 0;
                    f.span(kAtom_charge)[order[7]] = 0;
                }
                eval.run(f);
                for (int i = 0; i < n; ++i)
                    order.at(f.span(kAtom_tag)[i]) = i;
                std::printf(
                    "{\"style\":\"%s\",\"case\":\"%s\",\"values\":[%.17g",
                    screened ? "long" : "cut", run ? "edited" : name.data(),
                    f.meta.get(kEnergy));
                for (int i : order)
                    std::printf(",%.17g,%.17g,%.17g", f.span(kAtom_fx)[i],
                                f.span(kAtom_fy)[i], f.span(kAtom_fz)[i]);
                for (int k = 0; k < 6; ++k)
                    std::printf(",%.17g", f.meta.get(kStress)[k]);
                std::puts("]}");
            }
        }
    }
}
