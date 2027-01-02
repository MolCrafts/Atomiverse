/// @file benchmarks/perf/semiempirical/td_dftb3_triplets_cpu.cpp
/// @brief Lowest molecular 3ob triplets in all-trans octatetraene.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "polyene.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::semiempirical;

// Three roots, 3ob-3-1 at 0 K, DampXH 4, PBE atomic spin, SCC 1e-12 e.
// AMD EPYC 9965, one thread each. Warm up once and alternate five batches
// of 32 calls. Best per call was 0.006945 s for Python DFTB3.td_casida on
// a prepared Frame and 0.047784 s for DFTB+ 26.1 (Stratmann, local CLI
// including startup and input, results.tag). Frozen atomic shifts prepared
// before timing reproduce the ThirdOrderFull orbitals in DFTB+ Casida,
// as in test_td_dftb3.cpp. All three energies agreed within 4e-8 eV.
ATV_PERF_CASE(s, {"semiempirical.td-dftb3-triplets-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "DFTB3 triplets of all-trans C8H10 with all 441 orbital pairs",
                  {"polyene"}})
{
    ATV::cpu::Frame frame(18);
    set_polyene(frame);
    DFTB3 method(DftbSkSet::ThreeOb);
    method.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    method.set_convergence(1e-12);
    method.set_max_iter(300);
    TdDftbResult states;
    auto call = [&] { states = method.td_casida(frame, 3, 0, 0, TdDftbChannel::triplet); };
    s.warmup(call);
    const auto calls = s.steps(32);
    s.measure(calls, "call", [&] {
        for (ATV::BigInt i = 0; i < calls; ++i)
            call();
    });
    s.check_oracle("lowest_triplet", states.energy_ev.at(0), 2.5571322583813, 1e-4, 0., "eV",
                   "DFTB+ 26.1 results.tag, Casida with the frozen ThirdOrderFull shifts");
    s.metric("lowest_triplet", states.energy_ev.at(0), "eV");
    const auto& f = states.oscillator_strength;
    s.check_invariant("dipole_strength", std::sqrt(std::inner_product(f.begin(), f.end(), f.begin(), 0.)), 1e-12,
                      "dimensionless", "Electric dipole transitions conserve spin");
}
} // namespace
