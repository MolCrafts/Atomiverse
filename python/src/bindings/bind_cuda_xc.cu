#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/xc/xc_pbe.cuh"
#include "xc_names.h"
#include <limits>
#include <memory>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

namespace nb = nanobind;
using namespace nb::literals;

void bind_cuda_xc(nb::module_& m) {
    using ATV::electronic::PbeEndpoint;
    using namespace ATV::cuda::xc;
    using Grid = nb::ndarray<nb::numpy, const double, nb::shape<8, -1>,
                             nb::c_contig, nb::device::cpu>;
    nb::enum_<SpinDensityPolicy>(m, "SpinDensityPolicy")
        .value("PositivePart", SpinDensityPolicy::PositivePart)
        .value("RawFunctional", SpinDensityPolicy::RawFunctional);
    m.def(
        "xc_pbe_spin_grid",
        [](const std::string& xc, Grid input, SpinDensityPolicy policy,
           PbeEndpoint endpoint) {
            const auto type = xc_from_name(xc);
            const auto n = input.shape(1);
            if (!n || n > std::numeric_limits<int>::max())
                throw std::invalid_argument("grid requires 1..INT_MAX points");
            // This standalone call retrieves all channels before returning.
            // Let CUDA stage pageable transfers directly from and to NumPy.
            auto output = nb::module_::import_("numpy").attr("empty")(
                nb::make_tuple(9, n), "float64");
            using Result = nb::ndarray<nb::numpy, double, nb::shape<9, -1>,
                                       nb::c_contig, nb::device::cpu>;
            auto result = nb::cast<Result>(output, false);
            double* r = nullptr;
            ATV_CUDA_CHECK(
                ATV::cuda::device_malloc(&r, 11 * n * sizeof(double)));
            std::unique_ptr<double, decltype(&cudaFree)> device(r, cudaFree);
            ATV_CUDA_CHECK(cudaMemcpyAsync(r, input.data(),
                                           8 * n * sizeof(double),
                                           cudaMemcpyHostToDevice, nullptr));
            xc_pbe_spin_grid(type, r, r + n, r + 2 * n, r + 3 * n, r + 4 * n,
                             r + 5 * n, r + 6 * n, r + 7 * n, r + 8 * n,
                             r + 9 * n, r + 10 * n, static_cast<int>(n),
                             nullptr, policy, endpoint);
            ATV_CUDA_CHECK(cudaMemcpyAsync(result.data(), r + 2 * n,
                                           9 * n * sizeof(double),
                                           cudaMemcpyDeviceToHost, nullptr));
            ATV_CUDA_CHECK(cudaStreamSynchronize(nullptr));
            return output;
        },
        "xc"_a, "grid"_a.noconvert(),
        "policy"_a = SpinDensityPolicy::PositivePart,
        "endpoint"_a = PbeEndpoint::Native,
        "Evaluate a contiguous float64 (8,N) array of two densities and two "
        "xyz gradients in atomic units. Return a new (9,N) array of six "
        "fluxes, two potentials and energy per electron.");
}
