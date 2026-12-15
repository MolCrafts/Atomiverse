#include "atomiverse/cuda/planewave/pw_solver.cuh"
#include "case.h"

int main(int argc, char** argv) {
    return d2_dispersion_main(argc, argv, d2_dispersion<ATV::cuda::pw::PW>);
}
