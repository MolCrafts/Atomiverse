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
};

class GammaMp {
    struct Storage;
    std::unique_ptr<Storage> data_;
    DeviceDensity& density_;
  public:
    GammaMp(DeviceDensity& density, const cpu::pw::internal::PWSetup& problem,
            int bands, double width);
    ~GammaMp();
    void prepare_loop(int budget, double tolerance);
    void launch();
    GammaState retrieve(cpu::pw::PWResult&, double& residual);
};
}
