#include <cstdio>
#include <string_view>

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_morse.h"
#include "atomiverse/cpu/potentials/pair_wca.h"
#include "atomiverse/cpu/potentials/pair_yukawa.h"

int main(int argc, char** argv) {
    using namespace ATV;
    if (argc != 2)
        return 2;
    std::string_view style(argv[1]);
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12.0);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_x)[i] = 4 + i * 0.75;
        f.span(kAtom_y)[i] = 4 + i * 0.5;
        f.span(kAtom_z)[i] = 4 + i * 0.25;
    }
    cpu::Evaluate eval;
    eval.set_units("lj");
    eval.enable_profiling(ProfileLevel::off);
    eval.set_neighbor(cpu::md::NeighborList<>{3.0, 0.3});
    if (style == "wca")
        eval.set_evaluator(cpu::PairWCA{1.0, 1.0});
    else if (style == "yukawa")
        eval.set_evaluator(cpu::PairYukawa{2.0, 0.8, 3.0});
    else if (style == "morse")
        eval.set_evaluator(cpu::PairMorse{1.5, 2.0, 1.1, 3.0});
    else
        return 2;
    eval.build();
    eval.run(f);
    std::printf("[%.17g", f.meta.get(kEnergy));
    for (int tag = 0; tag < 2; ++tag) {
        const int i = f.span(kAtom_tag)[0] == tag ? 0 : 1;
        if (f.span(kAtom_tag)[i] != tag)
            return 1;
        std::printf(",%.17g,%.17g,%.17g", f.span(kAtom_fx)[i],
                    f.span(kAtom_fy)[i], f.span(kAtom_fz)[i]);
    }
    for (int i = 0; i < 6; ++i)
        std::printf(",%.17g", f.meta.get(kStress)[i]);
    std::puts("]");
}
