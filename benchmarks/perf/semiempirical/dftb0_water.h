#pragma once

#include "nddo_water.h"
#include "polyene.h"
#include <numeric>

namespace atv_perf
{
// All-trans C1200H1202, mio-1-1 at 0 K (600 double bonds, 6002 orbitals).
// One warm-up then five alternating public Python calc_forces calls and
// DFTB+ 26.1 runs (SCC=No, PrintForces and WriteResultsTag, same Bohr
// coordinates). Best wall times with one active host thread on AMD EPYC
// 9655: CPU 21.8502 s, GeForce RTX 5090 FP64 3.68057 s, reference 25.3962 s.
// Each sample checked energy, all charges and signed force components.
// atv_perf run --case semiempirical.dftb0-cuda --variant polyene --size 600 --steps 1 --threads 1
template <class DFTB0>
void dftb0_water(Session& s)
{
    const bool chain = s.variant() == "polyene";
    const int size = s.size(chain ? 600 : 16);
    auto frame = chain ? ATV::cpu::Frame(4 * size + 2) : nddo_water::water_cluster(size);
    if (chain)
    {
        frame.box = ATV::cpu::Box::orthorhombic(3. * size + 40., .1 * size + 40., 40.);
        polyene(frame, size);
    }
    const bool cold = s.variant().ends_with("-cold");
    const bool forces = chain || s.variant().starts_with("forces");
    DFTB0 method;
    auto evaluate = [&](DFTB0& active) {
        if (forces)
        {
            active.calc_forces(frame);
        }
        else
        {
            active.calc_energy(frame);
        }
    };
    auto call = [&] {
        if (cold)
        {
            DFTB0 fresh;
            evaluate(fresh);
        }
        else
        {
            evaluate(method);
        }
    };
    s.warmup(call);
    const auto calls = s.steps(chain ? 1 : 10);
    s.measure(calls, "call", [&] {
        for (ATV::BigInt i = 0; i < calls; ++i)
            call();
    });
    const double energy = frame.meta.get(ATV::kEnergy);
    s.metric("energy", energy, "eV");
    if (chain && size == 600)
    {
        s.check_oracle("total_energy", energy, -68252.36250916362, 1e-6, 0., "eV",
                       "DFTB+ 26.1 results.tag, mio-1-1, SCC=No, C1200H1202");
    }
    const auto q = frame.span(ATV::kAtom_charge);
    s.check_invariant("net_charge", std::accumulate(q.data(), q.data() + frame.nlocal(), 0.0), 1e-7, "e",
                      "Neutral closed-shell molecule");
}
} // namespace atv_perf
