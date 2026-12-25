// Public Evaluate replay. Read tools/lammps_oracle/inputs/tip4p_cut/cases on stdin.
#include <cstdio>
#include <iostream>
#include <string>
#include <utility>

#include "atomiverse/core/units.h"
#ifdef TIP4P_CUDA
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut_tip4p_cut.cuh"
namespace backend = ATV::cuda;
using List = ATV::cuda::NeighborList;
#else
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_tip4p_cut.h"

namespace backend = ATV::cpu;
using List = ATV::cpu::md::NeighborList<>;
#endif
using namespace ATV;

int main() {
    // data.water in tag order, with the same shuffled storage order below.
    constexpr double xyz[][3] = {{15.65, 7.3, 7.45}, {.21, 8.04, 7.65},
                                 {.26, 6.59, 7.21},  {2.80, 7.85, 7.73},
                                 {2.19, 7.56, 8.44}, {2.25, 7.96, 6.98}};
    std::string name;
    while (std::cin >> name) {
        double shift, d, lj, coul, eps, qo, qh, s12, s13;
        if (!(std::cin >> shift >> d >> lj >> coul >> eps >> qo >> qh >> s12
              >> s13))
            return 1;
        cpu::Frame f(6);
        auto cell = Mat3::diagonal(16, 16, 16);
        cell(1, 2) = 1.25;
        f.box = cpu::Box(cell);
        constexpr int order[]{5, 1, 3, 6, 4, 2};
        for (int i = 0; i < 6; ++i) {
            const int site = order[i] - 1;
            const bool oxygen = site % 3 == 0;
            f.span(kAtom_tag)[i] = order[i];
            f.span(kAtom_type)[i] = oxygen ? 1 : 2;
            f.span(kAtom_mass)[i] = oxygen ? 15.9994 : 1.008;
            f.span(kAtom_charge)[i] = oxygen ? qo : qh;
            f.span(kAtom_x)[i] = xyz[site][0] + (site >= 3 ? shift : 0);
            f.span(kAtom_y)[i] = xyz[site][1];
            f.span(kAtom_z)[i] = xyz[site][2];
        }
        f.rebuild_tag_index(0, 6);
        for (int t : {1, 4}) {
            f.add_bond(t, t + 1, 0);
            f.add_bond(t, t + 2, 0);
            f.add_angle(t + 1, t, t + 2, 0);
        }
        f.build_special_list();
        backend::PairLJCutTip4pCut pair{
            1,   2,       d,  .9572, 104.52 * units::kDegreeInRad,
            eps, 3.15365, lj, coul};
        pair.set_special_bonds(s12, s13, 0);
        backend::Evaluate eval;
        eval.set_units("lj");
        eval.set_neighbor(List{pair.neighbor_cutoff(), .1});
        eval.set_evaluator(std::move(pair));
        eval.build();
        eval.run(f);
        f.clear_tag_index();
        f.rebuild_tag_index(0, f.nlocal());
        const auto& index = f.meta.get(cpu::kTagIndex);
        std::printf("{\"case\":\"%s\",\"values\":[%.17g", name.c_str(),
                    f.meta.get(kEnergy));
        for (int tag = 1; tag <= 6; ++tag) {
            const int i = index.at(tag);
            std::printf(",%.17g,%.17g,%.17g", f.span(kAtom_fx)[i],
                        f.span(kAtom_fy)[i], f.span(kAtom_fz)[i]);
        }
        for (int k = 0; k < 6; ++k)
            std::printf(",%.17g", f.meta.get(kStress)[k]);
        std::puts("]}");
    }
}
