#include "atomiverse/cuda/planewave/pw_solver.cuh"
#include "case.h"

int main(int argc, char** argv) {
    return nlcc_main(argc, argv, nlcc<ATV::cuda::pw::PW>);
}
