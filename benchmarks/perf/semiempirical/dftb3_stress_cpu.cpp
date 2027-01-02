/// @file benchmarks/perf/semiempirical/dftb3_stress_cpu.cpp
/// @brief Gamma stress of sheared 3ob water. Repeat the cell --size times per axis.
/// AMD EPYC 9754, one active thread each. At --size 7 (343 waters, 2058 orbitals),
/// the best of five alternating calls after one warm-up each was 18.6639 s for
/// Python calc_stress and 43.7451 s for DFTB+ 26.1 including startup and results.tag.
/// Both used 3ob-3-1, full third order, X-H damping exponent 4, 0 K, SCC 1e-10 e
/// and Ewald tolerance 1e-13. At --size 8 the reference exceeded 120 s.
/// The largest absolute stress difference across the tensor was 1.68e-10 eV/Å³ or less.
///
/// --variant diagonal --size 4 uses 64 waters with on-site cubic terms only.
/// With the same thresholds and protocol on one AMD EPYC 9965 thread, the best
/// of five alternating calls was 0.157482 s for Python calc_stress and 1.098921 s
/// for DFTB+ 26.1 (ThirdOrder=Yes, ThirdOrderFull=No, including startup and
/// results.tag). All nine entries agreed within 1.66e-10 eV/Å³ in each pair.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include <algorithm>
#include <cmath>

namespace
{
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.dftb3-stress-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "DFTB3 Gamma stress of a sheared water supercell",
                  {"stress", "diagonal"}})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const int n = s.size(7);
    cpu::Frame frame(3 * n * n * n);
    auto cell = Mat3::diagonal(4.8, 4.9, 5.1);
    cell(0, 1) = .41;
    cell(0, 2) = -.27;
    cell(1, 2) = .31;
    frame.box = cpu::Box(cell * n);
    constexpr double xyz[][3] = {{.25, .35, .45}, {1.23, .37, .42}, {-.01, 1.31, .57}};
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        const int copy = a / 3;
        const int ix = copy / (n * n);
        const int iy = copy / n % n;
        const int iz = copy % n;
        const auto shift = cell * Vec3{static_cast<double>(ix), static_cast<double>(iy), static_cast<double>(iz)};
        frame.span(kAtom_atomic_number)[a] = a % 3 == 0 ? 8 : 1;
        frame.span(kAtom_x)[a] = xyz[a % 3][0] + shift[0];
        frame.span(kAtom_y)[a] = xyz[a % 3][1] + shift[1];
        frame.span(kAtom_z)[a] = xyz[a % 3][2] + shift[2];
    }
    DFTB3 method{DftbSkSet::ThreeOb, DftbBoundary::lattice};
    if (s.variant() == "diagonal")
        method.set_third_order(DftbThirdOrder::diagonal);
    method.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    method.set_convergence(1e-10);
    method.set_max_iter(200);
    std::array<double, 6> stress{};
    auto call = [&] { stress = method.calc_stress(frame); };
    s.warmup(call);
    s.measure(1, "call", call);
    s.metric("energy", method.last_energy(), "eV");
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.metric("stress_xy", stress[3], "eV/A^3");
    double error = 0.;
    for (std::size_t i = 0; i < stress.size(); ++i)
        error = std::max(error, std::abs(stress[i] - frame.meta.get(kStress)[i] / frame.box.volume()));
    s.check_invariant("virial", error, 1e-12, "eV/A^3", "Extensive virial divided by volume");
    s.check_invariant("charge_residual", method.last_scc_residual(), method.tol(), "e", "Maximum SCC residual");
}
} // namespace
