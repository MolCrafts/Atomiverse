/// @file benchmarks/perf/pw/pw.cu
/// @brief pw.si-supercell: complete CUDA plane-wave LSDA SCF calls on
///        diamond-Si supercells (si_supercell.h), checked against the
///        PseudoDojo E_min band and cpu::pw::PW with the same settings.
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/planewave/pw.cuh"
#include "pz81.h"
#include "si_supercell.h"

namespace {
using namespace ATV;
using namespace atv_perf;
using namespace atv_perf::pw_si;

ATV_PERF_CASE(s, {"pw.si-supercell",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "CUDA plane-wave LSDA SCF call, diamond-Si supercell",
                  {"lsda"},
                  0.03,
                  1e-3}) {
    const auto o = settings(s);
    const auto prototype = make_si_supercell(size_of(s));
    ATV_CUDA_CHECK(cudaFree(nullptr));
    const auto r = run_case<cuda::pw::PW>(
        s, o, prototype, [] { ATV_CUDA_CHECK(cudaDeviceSynchronize()); });
    auto twin = built<cpu::pw::PW>(o, prototype);
    cpu::Frame f = prototype;
    const auto ref = twin->calc_energy(f);
    require(ref, "pw cpu twin");
    // Both SCFs stop once the density changes by less than tol between
    // iterations; the total energy at that point differs from the converged
    // one by O(tol) per atom (the energy expression is evaluated with the
    // last input/output densities, not variationally). 10 tol per atom
    // bounds it (measured 1.2e-6 Ry/atom at tol 1e-6, 8 atoms).
    s.check_cpu_twin("energy", r.energy, ref.energy,
                     10 * o.tol * prototype.nlocal(), 0.0, "Ry",
                     "cpu::pw::PW, same pseudopotential, cutoff, k mesh and "
                     "SCF settings; differs by FFT and reduction order and "
                     "the SCF stopping point");
}

ATV_PERF_CASE(s, {"pw.pz81-derivatives",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "PZ81 Gamma forces and stress including setup",
                  {"al2", "h3"},
                  0.03,
                  1e-3}) {
    pz81_derivatives<cuda::pw::PW>(s);
}

} // namespace
