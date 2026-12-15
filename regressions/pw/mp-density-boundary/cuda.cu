#include "atomiverse/cuda/planewave/pw_solver.cuh"
#include "case.h"

int main(int argc, char** argv) {
    return mp_density_boundary_main(argc, argv,
                                    mp_density_boundary<ATV::cuda::pw::PW>);
}
