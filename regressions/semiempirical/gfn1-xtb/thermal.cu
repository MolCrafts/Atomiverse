#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#include "thermal.h"
int main() {
    return thermal<ATV::cuda::Evaluate, ATV::cuda::semiempirical::GFN1>();
}
