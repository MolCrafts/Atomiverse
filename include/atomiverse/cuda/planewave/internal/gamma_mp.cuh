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
    // One block per spin, one warp for both spectra and an 8-entry Pulay ring.
    static bool fits(int modes, int bands, int depth) {
        return modes <= 128 && bands <= 16 && depth <= 8;
    }

    GammaMp(DeviceDensity&, const cpu::pw::internal::PWSetup&, int bands, double width,
            int limit, double tolerance);
    ~GammaMp();
    void launch();
    GammaState retrieve(cpu::pw::PWResult&, double& residual);
};
}
