#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/xc/xc_pbe.cuh"
#include "result_array.h"
#include "xc_names.h"
#include <limits>
#include <nanobind/stl/string.h>
#include <thrust/device_vector.h>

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
            auto out = nb::module_::import_("numpy").attr("empty")(
                nb::make_tuple(9, n), "float64");
            auto dst = nb::cast<MatrixArray>(out);
            thrust::device_vector<double> device(11 * n);
            double* r = device.data().get();
            ATV_CUDA_CHECK(cudaMemcpy(r, input.data(), 8 * n * sizeof(double),
                                      cudaMemcpyHostToDevice));
            xc_pbe_spin_grid(type, r, r + n, r + 2 * n, r + 3 * n, r + 4 * n,
                             r + 5 * n, r + 6 * n, r + 7 * n, r + 8 * n,
                             r + 9 * n, r + 10 * n, static_cast<int>(n),
                             nullptr, policy, endpoint);
            // Retrieve on the same default stream before releasing device storage.
            ATV_CUDA_CHECK(cudaMemcpy(dst.data(), r + 2 * n,
                                      9 * n * sizeof(double),
                                      cudaMemcpyDeviceToHost));
            return out;
        },
        "xc"_a, "grid"_a.noconvert(),
        "policy"_a = SpinDensityPolicy::PositivePart,
        "endpoint"_a = PbeEndpoint::Native,
        "Evaluate a contiguous float64 (8,N) array of two densities and two "
        "xyz gradients in atomic units. Return a new (9,N) array of six "
        "fluxes, two potentials and energy per electron.");
}
