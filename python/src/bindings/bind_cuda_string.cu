/// @file python/src/bindings/bind_cuda_string.cu
/// @brief CudaStringMethod: the string on the device, with device evaluators.
#include "bind_modules.h"
#include "string_binding.h"

#include "atomiverse/cpu/task/task_spec.h"
#include "atomiverse/cuda/path/string_method.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"

using namespace ATV;

void bind_cuda_string(nanobind::module_& m)
{
    namespace nb = nanobind;
    using Method = ATV::cuda::path::StringMethod;
    using Handle = python::StringBinding<Method>;
    python::bind_string<Method>(m, "CudaStringMethod")
        .def(
            "set_evaluator",
            [](Handle& self, const cpu::task::BondHarmonicParams& p) {
                self.require_idle();
                self.method.set_evaluator(ATV::cuda::BondHarmonic{p.K, p.r0});
            },
            nb::arg("comp"), "Append harmonic bonds, evaluated on the device.")
        .def(
            "set_evaluator",
            [](Handle& self, ATV::cuda::Component& evaluator) {
                self.require_idle();
                self.method.set_evaluator_ref(evaluator);
            },
            nb::arg("comp"), nb::keep_alive<1, 2>(), "Append a device evaluator that supports graph capture.");
}
