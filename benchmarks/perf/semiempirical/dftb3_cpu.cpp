/// @file benchmarks/perf/semiempirical/dftb3_cpu.cpp
/// @brief Hydrogen-bonded 3ob clusters, neutral start for every force call.
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "nddo_water.h"

#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::semiempirical;

ATV_PERF_CASE(s, {"semiempirical.dftb3-damping-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "3ob water cluster forces, --size in molecules, hydrogen exponent 3.5",
                  {"forces"}})
{
    const int waters = s.size(32);
    auto frame = nddo_water::water_cluster(waters);
    // Rotate adjacent layers by pi to balance dipoles. Perturb the orientation
    // and height of each water while preserving the monomer geometry.
    const int width = static_cast<int>(std::ceil(std::cbrt(waters)));
    auto x = frame.span(ATV::kAtom_x);
    auto y = frame.span(ATV::kAtom_y);
    auto z = frame.span(ATV::kAtom_z);
    for (int w = 0; w < waters; ++w)
    {
        const int layer = w / (width * width);
        const double sign = layer % 2 ? -1. : 1.;
        const double angle = .08 * std::sin(.7 * w);
        const double co = sign * std::cos(angle);
        const double si = sign * std::sin(angle);
        const int o = 3 * w;
        const double ox = x[o];
        const double oy = y[o];
        const double oz = z[o];
        for (int a = o; a < o + 3; ++a)
        {
            const double dx = x[a] - ox;
            const double dy = y[a] - oy;
            x[a] = 2.85 * (w % width) + co * dx - si * dy;
            y[a] = 2.85 * (w / width % width) + si * dx + co * dy;
            z[a] = 2.85 * layer + (z[a] - oz) + .04 * std::cos(.3 * w);
        }
    }
    DFTB3 method(DftbSkSet::ThreeOb);
    method.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    method.set_hydrogen_damping(3.5);
    method.set_convergence(1e-10);
    method.set_max_iter(200);
    auto call = [&] { method.calc_forces(frame); };
    s.warmup(call);
    const auto calls = s.steps(1);
    s.measure(calls, "call", [&] {
        for (ATV::BigInt i = 0; i < calls; ++i)
            call();
    });
    const auto q = frame.span(ATV::kAtom_charge);
    s.check_invariant("net_charge", std::accumulate(q.data(), q.data() + frame.nlocal(), 0.0), 1e-7, "e",
                      "Neutral cluster with doubly occupied orbitals");
    const std::array forces{frame.span(ATV::kAtom_fx), frame.span(ATV::kAtom_fy), frame.span(ATV::kAtom_fz)};
    std::array<double, 3> net{};
    double squared = 0;
    for (std::size_t d = 0; d < forces.size(); ++d)
    {
        const auto* f = forces[d].data();
        net[d] = std::accumulate(f, f + frame.nlocal(), 0.0);
        squared = std::inner_product(f, f + frame.nlocal(), f, squared);
    }
    if (!std::isfinite(squared) || squared == 0)
        throw std::runtime_error("Distorted DFTB3 cluster requires finite forces with nonzero norm");
    s.check_invariant("net_force", std::hypot(net[0], net[1], net[2]), 1e-8, "eV/A", "translation invariance");
}
} // namespace
