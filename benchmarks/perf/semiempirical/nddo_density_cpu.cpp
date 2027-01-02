/// @file benchmarks/perf/semiempirical/nddo_density_cpu.cpp
/// @brief AM1 force call and full AO density on an isolated water cluster.
#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/cpu/semiempirical/nddo_matrix.h"
#include "nddo_water.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.nddo-density-cpu --size 48 --threads 1
// The public Python equivalent constructs AM1(sto6g=True), sets the controls
// below, calls calc_forces(frame) and reads last_result().density_matrix.
// On one AMD EPYC 9965 thread, 48 distorted waters (144 atoms, 288 AOs)
// took 0.193468 s in Python and 0.671581 s in AmberTools 26.0 SQM 19.
// Best of five alternating pairs after warm-up. The Frame and input deck
// were ready before timing. The SQM time includes starting the executable.
// sqm -O -i sqm.in -o sqm.out, qm_theory='AM1', qmcharge=0, maxcyc=0,
// scfconv=1.d-8, tight_p_conv=1, itrmax=1000, printcharges=1, verbosity=0.
// SQM prints atomic populations as Mulliken charges rounded to 0.001 e.
// All charges from the density diagonal agreed within 0.000497 e.
ATV_PERF_CASE(s, {"semiempirical.nddo-density-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "AM1 STO-6G forces and full AO density, size in waters",
                  {"am1"},
                  0.03,
                  1e-5})
{
    nddo_water::require_single_thread(s);
    const int waters = s.size(48);
    auto frame = nddo_water::water_cluster(waters);
    const int n = 6 * waters;
    const auto dim = static_cast<std::size_t>(n);
    cpu::linalg::RealMatrix density;
    nddo_water::Result result;
    const auto run = [&] {
        cpu::semiempirical::AM1 method(0, 1, /*sto6g=*/true);
        // SQM 19 converts the energy threshold from kcal/mol using 23.061.
        method.set_convergence(1e-8, 1e-8 / 23.061);
        method.set_max_iter(nddo_water::kMaxIter);
        result = method.calc_forces(frame);
        density = cpu::linalg::RealMatrix::from_shape({dim, dim});
        cpu::semiempirical::NDDOMatrixBuilder{}.packed_to_dense(result.packed_density, n, density);
    };
    s.warmup(run);
    s.measure(1, "call", run);
    nddo_water::check_publication(result, frame);
    s.metric("scf_iterations", result.iterations, "count");
    double trace = 0;
    for (int i = 0; i < n; ++i)
        trace += density(i, i);
    s.check_invariant("electron_count_error", trace - 8.0 * waters, 1e-8, "e",
                      "The density trace counts eight valence electrons per neutral water.");
    if (waters == 48)
    {
        const double oxygen = 6.0 - density(0, 0) - density(1, 1) - density(2, 2) - density(3, 3);
        s.check_oracle("first_oxygen_charge", oxygen, -0.397, 0.000501, 0., "e",
                       "AmberTools 26.0 SQM 19 first Mulliken charge, rounding plus SCF error");
        s.check_oracle("total_energy", result.total_energy_ev, -16731.59317687, 0.001, 0., "eV",
                       "AmberTools 26.0 SQM 19 Total SCF energy at verbosity=4");
    }
}
} // namespace
