#include "bind_modules.h"
#include "xc_names.h"
#include <array>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <optional>
#include <span>

namespace nb = nanobind;
using namespace nb::literals;

namespace
{
using ATV::cpu::xc::XCType;

void evaluate_wb97m(const double* input, double* output, std::size_t n)
{
    using namespace ATV::electronic;
    const auto in = [&](std::size_t i) { return std::span(input + i * n, n); };
    const auto out = [&](std::size_t i) { return std::span(output + i * n, n); };
    const XcBatch batch{XcSpin::Collinear, in(0), in(1), in(2), in(3), in(4), in(5), in(6), {}, {}};
    XcOutput values{out(0), out(1), out(2), out(3), out(4), out(5), out(6), out(7), {}, {}};
    ATV::cpu::xc::BuiltinXc(XCType::WB97M).evaluate(batch, XcOrder::First, values);
}
} // namespace

void bind_xc(nb::module_& m)
{
    using ATV::electronic::PbeEndpoint;
    nb::enum_<PbeEndpoint>(m, "PbeEndpoint")
        .value("Native", PbeEndpoint::Native)
        .value("LowDensity", PbeEndpoint::LowDensity);
    m.def(
        "evaluate_xc",
        [](const std::string& xc, double a, double b, double aa, double ab, double bb, PbeEndpoint endpoint,
           std::optional<double> tau_a, std::optional<double> tau_b) {
            const auto type = xc_from_name(xc, XCScope::CpuPoint);
            if (type == XCType::WB97M)
            {
                if (!tau_a || !tau_b)
                    throw std::invalid_argument("WB97M requires both tau_a and tau_b");
                if (endpoint != PbeEndpoint::Native)
                    throw std::invalid_argument("XC: LowDensity requires PBE");
                const std::array input{a, b, aa, ab, bb, *tau_a, *tau_b};
                std::array<double, 8> result{};
                evaluate_wb97m(input.data(), result.data(), 1);
                return nb::make_tuple(result[0], result[1], result[2], result[3], result[4], result[5], result[6],
                                      result[7]);
            }
            if (tau_a || tau_b)
                throw std::invalid_argument("tau_a and tau_b are only valid for WB97M");
            const auto v = ATV::cpu::xc::evaluate_xc(type, a, b, aa, ab, bb, false, endpoint);
            return nb::make_tuple(v.energy_density, v.vrho_alpha, v.vrho_beta, v.vsigma_aa, v.vsigma_ab, v.vsigma_bb);
        },
        "xc"_a, "rho_a"_a, "rho_b"_a, "sigma_aa"_a = 0., "sigma_ab"_a = 0., "sigma_bb"_a = 0.,
        "endpoint"_a = PbeEndpoint::Native, nb::kw_only(), "tau_a"_a = nb::none(), "tau_b"_a = nb::none(),
        "Evaluate a spin point in atomic units. Return energy per volume, "
        "two local potentials and aa, ab, bb Gram derivatives. WB97M requires "
        "tau_a and tau_b and appends their derivatives. It excludes exact exchange "
        "and VV10. Below total density 1e-13 all WB97M outputs vanish. Otherwise "
        "the energy uses the original total density and the partials are evaluated "
        "at the screened point without differentiating the bounds. PW92 returns "
        "the PW92 LDA correlation alone. WB97X returns the semilocal contribution only. "
        "PW86PBE masks small exchange "
        "gradients. LowDensity requires PBE.");

    using Grid = nb::ndarray<nb::numpy, const double, nb::shape<7, -1>, nb::c_contig, nb::device::cpu>;
    m.def(
        "evaluate_xc",
        [](const std::string& xc, const Grid& grid) {
            if (xc_from_name(xc, XCScope::CpuPoint) != XCType::WB97M)
                throw std::invalid_argument("XC: seven-channel grid requires WB97M");
            const auto n = grid.shape(1);
            if (!n)
                throw std::invalid_argument("XC: grid requires at least one point");
            auto output = nb::module_::import_("numpy").attr("empty")(nb::make_tuple(8, n), "float64");
            using Result = nb::ndarray<nb::numpy, double, nb::shape<8, -1>, nb::c_contig, nb::device::cpu>;
            auto result = nb::cast<Result>(output, false);
            {
                nb::gil_scoped_release release;
                evaluate_wb97m(grid.data(), result.data(), n);
            }
            return output;
        },
        "xc"_a, "grid"_a.noconvert(),
        "Evaluate semilocal WB97M without exact exchange or VV10 on a C-contiguous "
        "float64 (7,N) grid in atomic units (N > 0). Rows are rho_a, rho_b, "
        "sigma_aa, sigma_ab, sigma_bb, tau_a, tau_b. Return a new (8,N) array "
        "of energy per volume and analytic partials in input order. The same WB97M "
        "screening rules as for a single point apply to each column.");
}
