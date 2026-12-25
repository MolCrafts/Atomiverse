#pragma once
#include "atomiverse/cpu/planewave/internal/ts_dispersion.h"
#include "atomiverse/cuda/device/compat/cuda_runtime.h"
#include "atomiverse/cuda/device/compat/cufft.h"
namespace ATV::cuda::pw::internal {
class TsDispersion {
    struct Storage;
    std::unique_ptr<Storage> data_;

  public:
    TsDispersion(const cpu::Frame&, const cpu::pw::internal::PWSetup&,
                 double tolerance, cudaStream_t);
    ~TsDispersion();
    // Capture into an open SCF body. Returns U(r), retaining n(r) for the final response.
    double* evaluate(double* valence);
    cufftDoubleComplex* potential_g();
    const double* correction() const;
    void add_derivatives(double* forces, double* virial);
    void stage();
    void publish(cpu::pw::PWResult&) const;
};
} // namespace ATV::cuda::pw::internal
