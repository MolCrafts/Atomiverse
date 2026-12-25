// Public single-point replay. See REFERENCE.md for the input stream format.
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "atomiverse/cpu/bias/harmonic_bias.h"
#include "atomiverse/cpu/bias/rmsd_cv.h"
#include "atomiverse/cpu/evaluate/evaluate.h"

#ifdef __CUDACC__
#include "atomiverse/cuda/bias/harmonic_bias.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
namespace backend = ATV::cuda;
#else
namespace backend = ATV::cpu;
#endif

using namespace ATV;

int main() {
    std::cout << std::setprecision(17);
    std::string name;
    while (std::cin >> name) {
        std::cin.exceptions(std::ios::failbit | std::ios::badbit);
        double k, center;
        int nr, n;
        std::cin >> k >> center >> nr >> n;
        cpu::Frame reference(nr), current(n);
        for (auto* f : {&reference, &current}) {
            f->box = cpu::Box::cubic(50);
            for (int i = 0; i < f->nlocal(); ++i) {
                std::cin >> f->span(kAtom_tag)[i] >> f->span(kAtom_x)[i]
                    >> f->span(kAtom_y)[i] >> f->span(kAtom_z)[i];
                f->span(kAtom_mass)[i] = 1;
                f->span(kAtom_type)[i] = 0;
            }
        }
        std::cin.exceptions(std::ios::badbit);
        backend::bias::HarmonicBias bias(
            std::make_unique<cpu::bias::RmsdCV>(reference), k, center);
        backend::Evaluate eval;
        eval.set_units("metal");
        eval.set_evaluator_ref(bias);
        eval.build();
        eval.run(current);
        std::vector<int> rows(n);
        std::iota(rows.begin(), rows.end(), 0);
        const auto tags = current.span(kAtom_tag);
        std::sort(rows.begin(), rows.end(),
                  [&](int a, int b) { return tags[a] < tags[b]; });
        std::cout << "{\"case\":\"" << name << "\",\"rmsd\":" << bias.last_cv()
                  << ",\"energy\":" << current.meta.get(kEnergy)
                  << ",\"tags\":[";
        for (int i : rows)
            std::cout << (i == rows.front() ? "" : ",") << tags[i];
        std::cout << "],\"forces\":[";
        for (int i : rows)
            std::cout << (i == rows.front() ? "" : ",") << "["
                      << current.span(kAtom_fx)[i] << ","
                      << current.span(kAtom_fy)[i] << ","
                      << current.span(kAtom_fz)[i] << "]";
        std::cout << "]}\n";
    }
}
