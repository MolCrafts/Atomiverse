#include "atomiverse/cuda/planewave/pw_solver.cuh"
#include "case.h"

int main(int argc, char** argv) {
    return skew_si<ATV::cuda::pw::PW>(argc, argv);
}
