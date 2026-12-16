#include "atomiverse/cuda/planewave/pw_solver.cuh"
#include "case.h"

int main(int argc, char** argv) {
    return periodic_dispersion_main(argc, argv,
                                    periodic_dispersion<ATV::cuda::pw::PW>);
}
