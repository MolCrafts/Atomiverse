/// @file benchmarks/perf/pw/pw_cpu.cpp
/// @brief pw.si-supercell-cpu: complete CPU plane-wave LSDA SCF calls on
///        diamond-Si supercells (si_supercell.h), checked against the
///        PseudoDojo E_min band.
#include "pz81.h"
#include "si_supercell.h"

namespace {
using namespace ATV;
using namespace atv_perf;
using namespace atv_perf::pw_si;

ATV_PERF_CASE(s, {"pw.si-supercell-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "CPU plane-wave LSDA SCF call, diamond-Si supercell",
                  {"lsda"},
                  0.03,
                  1e-3}) {
    const auto o = settings(s);
    run_case<cpu::pw::PW>(s, o, make_si_supercell(size_of(s)), [] {});
}

ATV_PERF_CASE(s, {"pw.pz81-derivatives-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "PZ81 Gamma forces and stress including setup",
                  {"al2", "h3"},
                  0.03,
                  1e-3}) {
    pz81_derivatives<cpu::pw::PW>(s);
}

} // namespace
