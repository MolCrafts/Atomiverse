#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/ewald_2d.h"
#include <iomanip>
#include <iostream>
#include <vector>

using namespace ATV;

int main() {
    std::string name, style;
    double height, alpha, cutoff, accuracy;
    int n;
    std::cout << std::setprecision(17);
    while (std::cin >> name >> style >> height >> alpha >> cutoff >> accuracy
           >> n) {
        cpu::Frame f(n);
        f.box = cpu::Box::orthorhombic(12, 10, height);
        for (int i = 0; i < n; ++i) {
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_type)[i] = 0;
            f.span(kAtom_mass)[i] = 1;
            if (!(std::cin >> f.span(kAtom_x)[i] >> f.span(kAtom_y)[i]
                  >> f.span(kAtom_z)[i] >> f.span(kAtom_charge)[i]))
                return 1;
        }
        cpu::Evaluate eval;
        eval.set_units(style);
        eval.set_neighbor(cpu::md::NeighborList<>{cutoff, .2});
        eval.set_evaluator(cpu::Ewald2D{alpha, cutoff, accuracy});
        eval.build();
        eval.run(f);
        std::vector<int> rows(n, -1);
        for (int i = 0; i < n; ++i)
            rows.at(f.span(kAtom_tag)[i] - 1) = i;
        std::cout << name << ' ' << f.meta.get(kEnergy);
        for (int i : rows) {
            if (i < 0)
                return 1;
            std::cout << ' ' << f.span(kAtom_fx)[i] << ' '
                      << f.span(kAtom_fy)[i] << ' ' << f.span(kAtom_fz)[i];
        }
        for (int i = 0; i < 6; ++i)
            std::cout << ' ' << f.meta.get(kStress)[i];
        std::cout << std::endl;
    }
}
