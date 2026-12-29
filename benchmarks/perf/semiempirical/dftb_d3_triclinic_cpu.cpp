/// @file benchmarks/perf/semiempirical/dftb_d3_triclinic_cpu.cpp
/// @brief Gamma-point mio water in a skew cell, forces with pair or pair plus ATM dispersion.
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "nddo_water.h"

#include <numeric>

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::semiempirical;

ATV_PERF_CASE(s, {"semiempirical.dftb-d3-triclinic-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Periodic SCC water forces, --size in molecules",
                  {"pair", "atm"},
                  0.03,
                  1e-5})
{
    const int waters = s.size(128);
    auto frame = nddo_water::water_cluster(waters);
    const int layers = (waters + 15) / 16;
    auto cell = ATV::Mat3::diagonal(16., 16., 4. * layers);
    cell(0, 1) = .77;
    cell(0, 2) = -.36;
    cell(1, 2) = .53;
    frame.box.set_cell(cell);
    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::lattice);
    method.set_convergence(1e-10);
    method.set_max_iter(200);
    method.set_mixing(.3);
    method.set_ewald(10., 1e-11);
    method.set_dispersion(
        DftbD3{.periodic = true, .three_body = s.variant() == "atm", .cutoff = 22 * ATV::units::kBohrInAngstrom});
    auto call = [&] { method.calc_forces(frame); };
    s.warmup(call);
    const auto calls = s.steps(1);
    s.measure(calls, "call", [&] {
        for (ATV::BigInt i = 0; i < calls; ++i)
            call();
    });
    const auto q = method.last_charges();
    s.check_invariant("net_charge", std::accumulate(q.begin(), q.end(), 0.), 1e-7, "e",
                      "Neutral closed-shell water cell");
}
} // namespace
