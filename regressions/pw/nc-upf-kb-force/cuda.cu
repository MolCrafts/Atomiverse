#include "atomiverse/cuda/planewave/internal/pw_forces.cuh"
#include "case.h"

int main() {
    return displaced_si<ATV::cuda::pw::PW,
                        ATV::cuda::pw::internal::ForceBreakdown>();
}
