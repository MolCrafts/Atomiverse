/// @file benchmarks/perf/semiempirical/dftb0_periodic_cpu.cpp
/// @brief Periodic water and distorted diamond, mio-1-1 or thermal 3ob-3-1, non-SCC, folded meshes.
// atv_perf run --case semiempirical.dftb0-periodic-cpu --variant diamond --size 4 --threads 1 --repeats 1
// 512 C, folded 2x2x2, AMD EPYC 9655, one thread each, best of five alternating warm runs.
// Native 15.0817 s, Python calc_forces 16.6429 s, DFTB+ 26.1 (dftb+ including startup and results.tag) 20.3328 s.
// atv_perf run --case semiempirical.dftb0-periodic-cpu --variant diamond-3ob-fermi --size 2 --threads 1
// 64 C, folded 4x4x4, 3ob-3-1 at 6000 K. AMD EPYC 9965, one thread each, best of five
// alternating runs after warm-up. Python calc_forces on the prepared Frame took 0.53884 s.
// DFTB+ 26.1 with SCC=No, PrintForces and WriteResultsTag took 1.15708 s including startup.
#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "nddo_water.h"

#include <cmath>
#include <numeric>
#include <stdexcept>

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::semiempirical;

ATV_PERF_CASE(s, {"semiempirical.dftb0-periodic-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Periodic DFTB0 forces, --size in waters or conventional diamond cells per axis",
                  {"forces", "diamond", "diamond-3ob-fermi"},
                  0.03,
                  1e-5})
{
    ATV::cpu::Frame frame;
    const bool thermal = s.variant() == "diamond-3ob-fermi";
    DFTB0 method(DftbBoundary::lattice, thermal ? DftbSkSet::ThreeOb : DftbSkSet::MioSketch, 0, thermal ? 6000. : 0.);
    if (thermal || s.variant() == "diamond")
    {
        // Keep eight samples per conventional reciprocal axis before folding.
        const int edge = s.size(4);
        if (8 % edge != 0)
            throw std::invalid_argument("diamond --size must divide 8 to preserve k-point density");
        const int mesh = 8 / edge;
        method.set_k_points({.mesh = {mesh, mesh, mesh}});
        constexpr double a = 3.567;
        constexpr double fcc[][3] = {{0, 0, 0}, {.5, .5, 0}, {0, .5, .5}, {.5, 0, .5}};
        frame = ATV::cpu::Frame(8 * edge * edge * edge);
        frame.box = ATV::cpu::Box::orthorhombic(a * edge, a * edge, a * edge);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            const int cell = i / 8;
            const auto& site = fcc[i % 4];
            const double shift = i % 8 < 4 ? 0. : .25;
            const int ix = cell / (edge * edge);
            frame.span(ATV::kAtom_atomic_number)[i] = 6;
            frame.span(ATV::kAtom_tag)[i] = i + 1;
            frame.span(ATV::kAtom_mass)[i] = 12.011;
            frame.span(ATV::kAtom_x)[i] = a * (ix + site[0] + shift);
            frame.span(ATV::kAtom_y)[i] = a * (cell / edge % edge + site[1] + shift);
            frame.span(ATV::kAtom_z)[i] = a * (cell % edge + site[2] + shift);
        }
        frame.span(ATV::kAtom_x)[0] += .013;
        frame.span(ATV::kAtom_y)[0] += .007;
        frame.span(ATV::kAtom_z)[0] += .009;
    }
    else
    {
        const int waters = s.size(128);
        frame = nddo_water::water_cluster(waters);
        const int layers = (waters + 15) / 16;
        frame.box = ATV::cpu::Box::orthorhombic(16., 16., 4. * layers);
        method.set_k_points({.mesh = {3, 1, 1}});
    }
    auto call = [&] { method.calc_forces(frame); };
    s.warmup(call);
    s.measure(1, "call", call);
    const auto q = frame.span(ATV::kAtom_charge);
    s.check_invariant("net_charge", std::accumulate(q.data(), q.data() + frame.nlocal(), 0.), 1e-7, "e",
                      "Neutral cell");
    if (thermal)
    {
        s.check_invariant("electron_count", std::abs(method.last_electron_count() - 4. * frame.nlocal()), 1e-9, "e",
                          "Four valence electrons per carbon");
        if (frame.nlocal() == 64)
        {
            s.check_oracle("mermin_energy", method.last_energy(), -2983.6987751477814, 1e-5, 0., "eV",
                           "DFTB+ 26.1 results.tag, 3ob-3-1, SCC=No, Fermi 6000 K, folded 4x4x4");
        }
        s.metric("free_energy", method.last_energy(), "eV");
        s.metric("entropy", method.last_entropy(), "k_B");
    }
}
} // namespace
