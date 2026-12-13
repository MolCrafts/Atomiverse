#pragma once
#include "atomiverse/cuda/planewave/internal/device_density.cuh"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#include <memory>

namespace ATV::cuda::pw::internal {
struct GammaState {
    const cufftDoubleComplex* coefficients;
    const double* weights;
    const cufftDoubleComplex* density[2];
    double residual, norm_error;
    cudaStream_t stream;
};

class GammaMp {
    struct Storage;
    std::unique_ptr<Storage> data_;
    DeviceDensity& density_;
  public:
    GammaMp(DeviceDensity&, const cpu::pw::internal::PWSetup&, int bands, double width);
    ~GammaMp();
    void diagonalize();
    void mix(int iteration, double tolerance);
    GammaState retrieve(cpu::pw::PWResult&, double& residual);
};
}
