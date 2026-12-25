// Public single-point replay. See REFERENCE.md for the input stream format.
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "replay.h"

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
        replay::read(reference, current);
        backend::bias::HarmonicBias bias(
            std::make_unique<cpu::bias::RmsdCV>(reference), k, center);
        backend::Evaluate eval;
        eval.set_units("metal");
        eval.set_evaluator_ref(bias);
        eval.build();
        eval.run(current);
        replay::write(name, bias.last_cv(), current);
    }
}
