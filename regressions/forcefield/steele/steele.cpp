// Public Evaluate client for the Steele wall pins. See REFERENCE.md.
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#ifdef STEELE_CUDA
#include "atomiverse/cuda/dynamics/fix_wall_lj1043.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
namespace backend = ATV::cuda;
#else
#include "atomiverse/cpu/dynamics/fix_wall_lj1043.h"
#include "atomiverse/cpu/evaluate/evaluate.h"

namespace backend = ATV::cpu;
#endif
using namespace ATV;

int main() {
    std::cout << std::setprecision(17);
    std::string face;
    double plane, epsilon, sigma, cutoff;
    int n;
    while (std::cin >> face >> plane >> epsilon >> sigma >> cutoff >> n) {
        cpu::Frame frame(n);
        frame.box = cpu::Box::cubic(32);
        for (int i = 0; i < n; ++i) {
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_type)[i] = 0;
            frame.span(kAtom_mass)[i] = 39.948;
            if (!(std::cin >> frame.span(kAtom_x)[i] >> frame.span(kAtom_y)[i]
                  >> frame.span(kAtom_z)[i]))
                return 2;
        }
        backend::Evaluate eval;
        eval.set_units("metal");
        eval.enable_profiling(ProfileLevel::off);
        eval.on(evaluate::Phase::evaluate)
            .add(backend::md::FixWallLJ1043{face[0] - 'x',
                                            face.substr(1) == "lo" ? -1 : 1,
                                            plane, epsilon, sigma, cutoff});
        eval.build();
        eval.run(frame);

        std::vector<int> rows(n, -1);
        for (int i = 0; i < n; ++i)
            rows.at(frame.span(kAtom_tag)[i] - 1) = i;
        std::cout << '[' << frame.meta.get(kEnergy);
        for (int i : rows) {
            if (i < 0)
                return 2;
            std::cout << ',' << frame.span(kAtom_fx)[i] << ','
                      << frame.span(kAtom_fy)[i] << ','
                      << frame.span(kAtom_fz)[i];
        }
        for (int i = 0; i < 6; ++i)
            std::cout << ',' << frame.meta.get(kStress)[i];
        std::cout << "]\n";
    }
}
