// Public Evaluate replay of pin_damped_coulomb.py.
#ifdef __CUDACC__
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_damped_coulomb.cuh"
#else
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_damped_coulomb.h"
#endif
#include <cstdio>
#include <string_view>
#include <vector>

using namespace ATV;
#ifdef __CUDACC__
namespace backend = ATV::cuda;
using List = backend::NeighborList;
#else
namespace backend = ATV::cpu;
using List = cpu::md::NeighborList<>;
#endif

template <class Pair>
void replay(const char* style, double alpha) {
    constexpr double xyz[][3] = {
        {15, 4, 4}, {.125, 4.5, 4.375}, {.75, 5.625, 5.25}, {1.25, 6.25, 6.125},
        {4, 3, 5},  {8, 4, 4},          {6, 4, 4},          {1, 3, 6}};
    constexpr double q[] = {.75, -.5, .5, -.75, .625, -.625, .25, -.25};
    constexpr int bonds[][2] = {{0, 1}, {1, 2}, {2, 3}, {4, 5}, {5, 7}};
    struct Case {
        std::string_view name;
        double s12, s13, s14;
        int n = 8;
        double x = 0;
    };
    constexpr Case cases[] = {{"ordinary", 1, 1, 1},
                              {"s12", 0, 1, 1},
                              {"s13", 1, 0, 1},
                              {"s14", 1, 1, 0},
                              {"mixed", .25, .5, .75},
                              {"zero", 0, 0, 0},
                              {"custom", .25, .5, .75},
                              {"isolated", 1, 1, 1, 1},
                              {"interior", 1, 1, 1, 2, 3.25},
                              {"bonded-interior", 0, 1, 1, 2, 3.25},
                              {"inside", 1, 1, 1, 2, 8.984375},
                              {"bonded-inside", 0, 1, 1, 2, 8.984375},
                              {"boundary", 1, 1, 1, 2, 9},
                              {"bonded-boundary", 0, 1, 1, 2, 9},
                              {"outside", 1, 1, 1, 2, 9.015625},
                              {"bonded-outside", 0, 1, 1, 2, 9.015625}};
    for (auto [name, s12, s13, s14, n, x] : cases) {
        backend::Evaluate eval;
        eval.set_units("lj");
        eval.set_neighbor(List{7, .5});
        Pair pair{alpha, 7};
        pair.set_special_bonds(s12, s13, s14);
        if (name == "custom")
            pair.set_coulomb_constant(.5);
        eval.set_evaluator(std::move(pair));
        eval.build();
        cpu::Frame f(n);
        f.box = cpu::Box::cubic(16);
        for (int i = 0; i < n; ++i) {
            f.span(kAtom_tag)[i] = i;
            f.span(kAtom_mass)[i] = 1;
            f.span(kAtom_charge)[i] = q[i];
            f.span(kAtom_x)[i] = n == 8 ? xyz[i][0] : (i ? x : 2);
            f.span(kAtom_y)[i] =
                n == 8 ? xyz[i][1] : (i && x == 3.25 ? 4.5 : 4);
            f.span(kAtom_z)[i] =
                n == 8 ? xyz[i][2] : (i && x == 3.25 ? 4.75 : 4);
        }
        f.rebuild_tag_index(0, n);
        if (n == 8) {
            for (const auto& [i, j] : bonds)
                f.add_bond(i, j, 0);
        } else if (name.starts_with("bonded-"))
            f.add_bond(0, 1, 0);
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
            std::printf("{\"style\":\"%s\",\"alpha\":%.17g,\"case\":\"%s\","
                        "\"values\":[%.17g",
                        style, alpha, run ? "edited" : name.data(),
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
int main() {
    for (double alpha : {.32, 0.}) {
        replay<backend::PairCoulDSF>("dsf", alpha);
        replay<backend::PairCoulWolf>("wolf", alpha);
    }
}
