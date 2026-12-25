#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/periodic_torsion.cuh"
#include "replay.h"
#include <cmath>
#include <numbers>

// Evaluate both pinned geometries independently of the optimizer.
int main() {
    namespace gpu = ATV::cuda;
    return replay([](cpu::Frame& f, const std::string&, int,
                     const double (*)[3]) {
        gpu::Evaluate eval(true, true);
        eval.set_units("metal");
        eval.set_evaluator(gpu::BondHarmonic{{0.5, 0.5}, {1, std::sqrt(2.)}});
        eval.set_evaluator(gpu::AngleHarmonic{{0.5}, {std::numbers::pi / 2}});
        eval.set_evaluator(gpu::DihedralFourier{{{{1., 1, 0.25}}}});
        eval.build();
        eval.run(f);
        print(f, "evaluate");
        return 0;
    });
}
