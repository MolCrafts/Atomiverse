/// @file benchmarks/perf/gpw/pdos_cpu.cpp
/// @brief Shell-resolved DOS of ideal cristobalite, --size cells along x.
///
/// AMD EPYC 9655, 312 bands, OMP_NUM_THREADS=16, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1.
/// Alternate Python GpwDft.build and Dos.compute from a fresh core guess, cp2k.psmp -i matched.inp
/// and atv_perf run --case gpw.pdos-cpu --threads 16 --warmup 0 --repeats 1.
/// Quickstep ENERGY, CORE, ADDED_MOS -1, DOS NLUMO -1, PDOS COMPONENTS FALSE, same settings below.
/// Best of five after warm-up (load 29–121) was 18.9329 s in Python, 17.8365 s in atv_perf and
/// 11.582 s for CP2K 2026.2 (total timer). Best of the first three was 19.2101, 17.9967 and 11.710 s.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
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
    const int copies = s.size(1);
    if (copies < 1 || copies > std::numeric_limits<int>::max() / 312)
        throw UsageError("Set --size to a positive number of cells with a representable band count");
    const int atoms = 24 * copies;
    cpu::Frame frame(atoms);
    frame.box = cpu::Box::orthorhombic(a * copies, a, a);
    // Diamond Si sublattices and the four Si-O-Si bond midpoints per fcc site.
    constexpr int fcc[4][3] = {{0, 0, 0}, {0, 1, 1}, {1, 0, 1}, {1, 1, 0}};
    constexpr int bond[4][3] = {{1, 1, 1}, {1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}};
    std::array positions{frame.span(kAtom_x), frame.span(kAtom_y), frame.span(kAtom_z)};
    for (int row = 0; row < atoms; ++row)
    {
        const int cell = row / 24;
        const int i = row % 24;
        frame.span(kAtom_atomic_number)[row] = i < 8 ? 14 : 8;
        for (int d = 0; d < 3; ++d)
        {
            const int site = i < 8 ? i % 4 : (i - 8) / 4;
            const double offset = i < 8 ? (i < 4 ? 0.0 : 0.25) : 0.125 * bond[i % 4][d];
            const double x = 0.5 * fcc[site][d] + offset;
            positions[d][row] = a * (x - std::floor(x)) + (d == 0 ? a * cell : 0.0);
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
    if (result.n_bands != 312 * copies || result.shell_channels.size() != 6)
        throw std::runtime_error("Expected the full Si and O s, p and d spectrum");
    double error = 0;
    for (const auto& row : result.shell_weights.at(0).at(0))
        error = std::max(error, std::abs(std::accumulate(row.begin(), row.end(), 0.) - 1));
    s.check_oracle("maximum shell sum error", error, 0., 1e-10, 0., "1",
                   "Löwdin completeness: each S-normalized band has unit projected norm");
}
} // namespace
