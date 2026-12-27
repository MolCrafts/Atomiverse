#include "xc_names.h"
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

namespace nb = nanobind;
using namespace nb::literals;

void bind_xc(nb::module_& m) {
    using ATV::electronic::PbeEndpoint;
    nb::enum_<PbeEndpoint>(m, "PbeEndpoint")
        .value("Native", PbeEndpoint::Native)
        .value("Libxc722Analytic", PbeEndpoint::Libxc722Analytic);
    m.def(
        "evaluate_xc",
        [](const std::string& xc, double a, double b, double aa, double ab,
           double bb, PbeEndpoint endpoint) {
            const auto v =
                ATV::cpu::xc::evaluate_xc(xc_from_name(xc, XCScope::CpuPoint),
                                          a, b, aa, ab, bb, false, endpoint);
            return nb::make_tuple(v.energy_density, v.vrho_alpha, v.vrho_beta,
                                  v.vsigma_aa, v.vsigma_ab, v.vsigma_bb);
        },
        "xc"_a, "rho_a"_a, "rho_b"_a, "sigma_aa"_a = 0., "sigma_ab"_a = 0.,
        "sigma_bb"_a = 0., "endpoint"_a = PbeEndpoint::Native,
        "Evaluate a spin point in atomic units. Return energy per volume, two "
        "local potentials and aa, ab, bb Gram derivatives. PW92 returns "
        "LDA_C_PW correlation alone. PW86PBE uses the QE exchange gradient "
        "mask. Libxc722Analytic "
        "requires PBE.");
}
