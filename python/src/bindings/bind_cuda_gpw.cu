#include "atomiverse/cuda/gpw/gpw_solver.cuh"
#include "gpw_binding.h"

void bind_cuda_gpw(nb::module_& m) {
    gpw_binding::bind_method<ATV::cuda::gpw::GpwDft>(m, "CudaGpwDft");
}
