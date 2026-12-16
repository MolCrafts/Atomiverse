#include "atomiverse/cuda/planewave/pw_solver.cuh"
#include "case.h"

int main(int argc, char** argv) {
    return nc_f_projectors_main(argc, argv, nc_f_projectors<ATV::cuda::pw::PW>);
}
