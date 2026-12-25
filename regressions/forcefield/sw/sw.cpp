// Public Evaluate client. Feed tools/lammps_oracle/inputs/sw/cases on stdin.
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/sw.h"

#ifdef SW_CUDA
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/sw.cuh"
namespace backend = ATV::cuda;
using List = ATV::cuda::NeighborList;
#else
namespace backend = ATV::cpu;
using List = ATV::cpu::md::NeighborList<>;
#endif

using namespace ATV;

int main() {
    std::cout << std::setprecision(17);
    std::string name, mapping;
    double x, y, z, xy, xz, yz;
    int n;
    while (std::cin >> name >> mapping >> x >> y >> z >> xy >> xz >> yz >> n) {
        auto h = Mat3::diagonal(x, y, z);
        h(0, 1) = xy;
        h(0, 2) = xz;
        h(1, 2) = yz;
        cpu::Frame frame(n);
        frame.box = cpu::Box(h);
        for (int tag = 0; tag < n; ++tag) {
            const int i = (tag + 1) % n;
            int type;
            double a, b, c;
            if (!(std::cin >> type >> a >> b >> c))
                return 2;
            frame.span(kAtom_x)[i] = a;
            frame.span(kAtom_y)[i] = b;
            frame.span(kAtom_z)[i] = c;
            frame.span(kAtom_tag)[i] = tag;
            frame.span(kAtom_type)[i] = type - 1;
            frame.span(kAtom_mass)[i] = 1;
            frame.span(kAtom_atomic_number)[i] =
                mapping == "Si" ? 14
                                : ((mapping == "Ga,N") == (type == 1) ? 31 : 7);
        }
        for (bool full : {true, false}) {
            auto sw = mapping == "Si"
                          ? backend::StillingerWeber{cpu::SWPotential{
                                                         molrs::Element::Si,
                                                         "stillinger-weber"},
                                                     full}
                          : backend::StillingerWeber{"GaN", full};
            backend::Evaluate eval;
            eval.set_units("metal");
            eval.enable_profiling(ProfileLevel::off);
            eval.set_neighbor(List{sw.neighbor_cutoff(), .3});
            eval.set_evaluator_ref(sw);
            eval.build();
            for (int pass = 0; pass < 2; ++pass) {
                eval.run(frame);
                std::vector<int> row(n, -1);
                for (int i = 0; i < n; ++i)
                    row.at(frame.span(kAtom_tag)[i]) = i;
                std::cout << "{\"case\":\"" << name << "\",\"threebody\":\""
                          << (full ? "on" : "off") << "\",\"pass\":" << pass
                          << ",\"values\":[" << frame.meta.get(kEnergy);
                for (int i : row) {
                    if (i < 0)
                        return 3;
                    std::cout << ',' << frame.span(kAtom_fx)[i] << ','
                              << frame.span(kAtom_fy)[i] << ','
                              << frame.span(kAtom_fz)[i];
                }
                for (int d = 0; d < 6; ++d)
                    std::cout << ',' << frame.meta.get(kStress)[d];
                std::cout << "]}\n";
            }
        }
    }
}
