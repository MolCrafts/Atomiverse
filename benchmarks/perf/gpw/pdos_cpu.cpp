/// @file benchmarks/perf/gpw/pdos_cpu.cpp
/// @brief Shell-resolved DOS of the 24-atom ideal cristobalite cell.
///
/// AMD EPYC 9655, OMP_NUM_THREADS=16, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1.
/// Alternate with CP2K 2026.2 (cp2k.psmp -i matched.inp, total timer), best of five after warm-up.
/// Quickstep ENERGY, CORE, ADDED_MOS -1, DOS NLUMO -1, PDOS COMPONENTS FALSE, same settings below.
/// 24 atoms, 312 bands: atv_perf run --case gpw.pdos-cpu --warmup 0 --repeats 1 took 17.1757 s
/// against 11.747 s. Omit --threads to keep BLAS serial.
/// 3 × 1 × 1 supercell, 72 atoms, 936 bands: Python GpwDft.build and Dos.compute from a fresh
/// core guess took 69.9747 s against 41.581 s (load 32–170).

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>

#include "../core/perf.h"
#include "atomiverse/cpu/gpw/bands_dos.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::gpw;
using namespace atv_perf;

ATV_PERF_CASE(s, {"gpw.pdos-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "PBE shell DOS of periodic silica from a fresh core guess",
                  {"silica"},
                  0.03,
                  1e-3})
{
    constexpr double a = 7.16;
    constexpr int atoms = 24;
    cpu::Frame frame(atoms);
    frame.box = cpu::Box::cubic(a);
    // Diamond Si sublattices and the four Si-O-Si bond midpoints per fcc site.
    constexpr int fcc[4][3] = {{0, 0, 0}, {0, 1, 1}, {1, 0, 1}, {1, 1, 0}};
    constexpr int bond[4][3] = {{1, 1, 1}, {1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}};
    std::array positions{frame.span(kAtom_x), frame.span(kAtom_y), frame.span(kAtom_z)};
    for (int i = 0; i < atoms; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i < 8 ? 14 : 8;
        for (int d = 0; d < 3; ++d)
        {
            const int site = i < 8 ? i % 4 : (i - 8) / 4;
            const double offset = i < 8 ? (i < 4 ? 0.0 : 0.25) : 0.125 * bond[i % 4][d];
            const double x = 0.5 * fcc[site][d] + offset;
            positions[d][i] = a * (x - std::floor(x));
        }
    }
    constexpr auto si = molrs::Element::Si;
    constexpr auto o = molrs::Element::O;
    DosResult result;
    auto solve = [&] {
        GpwDft method({Kind(si, GaussianBasis(si, "DZVP-MOLOPT-GTH"), GthPotential(si, "GTH-PBE-q4")),
                       Kind(o, GaussianBasis(o, "DZVP-MOLOPT-GTH"), GthPotential(o, "GTH-PBE-q6"))},
                      400, cpu::xc::XCType::PBE);
        method.set_grid(4, 40);
        method.set_local_pp_on_grid(false);
        method.set_eps_default(1e-12);
        method.set_lindep_threshold(1e-8);
        method.set_convergence(1e-10, 1e-10);
        method.set_max_iter(200);
        method.set_k_points(ATV::electronic::KPointList{{{0., 0., 0.}}, {1.}});
        method.build(frame);
        Dos dos;
        dos.set_k_points(std::nullopt);
        dos.set_shell_projection(true);
        result = dos.compute(method, frame);
    };
    s.warmup(solve);
    s.measure(1, "call", solve);
    s.metric("atoms", atoms, "count");
    s.metric("bands", result.n_bands, "count");
    if (result.n_bands != 312 || result.shell_channels.size() != 6)
        throw std::runtime_error("Expected the full Si and O s, p and d spectrum");
    double error = 0;
    for (const auto& row : result.shell_weights.at(0).at(0))
        error = std::max(error, std::abs(std::accumulate(row.begin(), row.end(), 0.) - 1));
    s.check_oracle("maximum shell sum error", error, 0., 1e-10, 0., "1",
                   "Löwdin completeness: each S-normalized band has unit projected norm");
}
} // namespace
