// Public Evaluate replay for tools/lammps_oracle/pin_lj_cut.py.
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef LJ_CUT_CUDA
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"

namespace backend = ATV::cuda;
using List = backend::NeighborList;
#else
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

namespace backend = ATV::cpu;
using List = backend::md::NeighborList<>;
#endif

using namespace ATV;

namespace {
struct Atom {
    int type;
    double x, y, z;
};

void sample(const std::string& name, const std::vector<Atom>& atoms,
            backend::PairLJCut& pair, int side = 12,
            bool unshifted_only = false) {
    for (std::string shift : {"default", "no", "yes"}) {
        if (unshifted_only && shift != "no")
            continue;
        if (shift != "default")
            pair.set_energy_shift(shift == "yes");
        const int n = static_cast<int>(atoms.size());
        cpu::Frame f(n);
        f.box = cpu::Box::cubic(side);
        for (int i = 0; i < n; ++i) {
            f.span(kAtom_tag)[i] = i;
            f.span(kAtom_type)[i] = atoms[i].type;
            f.span(kAtom_mass)[i] = 1;
            f.span(kAtom_x)[i] = atoms[i].x;
            f.span(kAtom_y)[i] = atoms[i].y;
            f.span(kAtom_z)[i] = atoms[i].z;
        }
        if (n == 5) {
            f.clear_tag_index();
            f.rebuild_tag_index(0, n);
            for (int i = 0; i < 3; ++i)
                f.add_bond(i, i + 1, 0);
            f.build_special_list();
        }

        backend::Evaluate eval;
        eval.set_units("lj");
        eval.enable_profiling(ProfileLevel::off);
        eval.set_neighbor(List{pair.pair_cutoff(), 0.3});
        eval.set_evaluator_ref(pair);
        eval.build();
        eval.run(f);

        std::vector<int> rows(n, -1);
        for (int i = 0; i < f.nlocal(); ++i)
            rows.at(f.span(kAtom_tag)[i]) = i;
        std::printf("{\"%s/%s\":[%.17g", name.c_str(), shift.c_str(),
                    f.meta.get(kEnergy));
        for (int i : rows) {
            if (i < 0)
                throw std::runtime_error("Missing owned tag");
            std::printf(",%.17g,%.17g,%.17g", f.span(kAtom_fx)[i],
                        f.span(kAtom_fy)[i], f.span(kAtom_fz)[i]);
        }
        for (int i = 0; i < 6; ++i)
            std::printf(",%.17g", f.meta.get(kStress)[i]);
        std::puts("]}");
    }
}
} // namespace

int main() {
    const std::vector<LJTypeCoeff> rows{{0, 0, 1, 1, 2}, {1, 1, 0.25, 1.25, 3}};
    struct Dimer {
        std::string name;
        int i, j;
        double cutoff;
    };
    for (const auto& [name, i, j, rc] :
         std::vector<Dimer>{{"scalar", 0, 0, 2.25},
                            {"diag1", 0, 0, 2},
                            {"diag2", 1, 1, 3},
                            {"mixed", 0, 1, 2.5},
                            {"override", 1, 0, 2.75}}) {
        auto dimer = [&](const char* point, double x, double y, double z) {
            auto pair = name == "scalar" ? backend::PairLJCut{1, 1, 2.25}
                                         : backend::PairLJCut{rows, 2.25};
            if (name == "override")
                pair.set_type_coeff({0, 1, 0.75, 1.0625, 2.75});
            sample(name + "/" + point, {{i, 4, 4, 4}, {j, x, y, z}}, pair);
        };
        dimer("oblique", 5, 4.5, 4.25);
        if (name == "scalar" || name == "mixed") {
            auto pair = name == "scalar" ? backend::PairLJCut{1, 1, 2.25}
                                         : backend::PairLJCut{rows, 2.25};
            for (int side : {12, 16}) {
                for (bool tail : {false, true}) {
                    pair.set_tail_correction(tail);
                    sample(name + (tail ? "/tail" : "/bare")
                               + std::to_string(side),
                           {{i, 4, 4, 4}, {j, 5, 4.5, 4.25}}, pair, side, true);
                }
            }
        }
        dimer("inside", 4 + rc - 1.0 / 64, 4, 4);
        dimer("cut", 4 + rc, 4, 4);
        dimer("outside", 4 + rc + 1.0 / 64, 4, 4);
    }
    for (std::string name : {"scalar", "typed"}) {
        for (std::string point : {"half", "chain", "scaled", "far"}) {
            auto pair = name == "scalar" ? backend::PairLJCut{1, 1, 2.25}
                                         : backend::PairLJCut{rows, 2.25};
            if (point == "half")
                pair.set_special_bonds(0.5, 1, 1);
            else if (point == "chain")
                pair.set_special_bonds(0, 0.5, 1);
            else
                pair.set_special_bonds(1, 0, 0.25);
            Atom last = point == "far" ? Atom{1, 6.75, 5.25, 4.5}
                                       : Atom{1, 5, 5.75, 4.5};
            sample(name + "/" + point,
                   {{0, 4, 4, 4},
                    {1, 5, 4.25, 4.125},
                    {0, 5.75, 5, 4.25},
                    last,
                    {0, 4.25, 4.5, 5.25}},
                   pair);
        }
    }
}
