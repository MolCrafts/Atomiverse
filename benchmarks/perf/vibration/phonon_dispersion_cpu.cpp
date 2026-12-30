// Alternating C/Si chain with 64 and 68 Å bonds, eight repeats and 201 q points.
// atv_perf run --case vibration.phonon-polarizations-cpu --size 26 --threads 1 --warmup 1 --repeats 5 --json -
// AMD EPYC 9655, one thread, best of five. With 24 sites at 99.074 ms, the first even basis
// above 100 ms for modes was 26 sites (208 after expansion).
// At 26 sites, modes / frequencies only took 117.809 / 60.448 ms natively and
// 120.033 / 60.368 ms from Python including array copies. The analytic reference has no run time.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/vibration/phonon.h"
#include "atomiverse/cpu/vibration/phonon_dispersion.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"vibration.phonon-polarizations-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Diatomic chain dispersion along the periodic axis",
                  {"modes", "frequencies"}})
{
    const int n = s.size(26);
    if (n < 2 || n % 2 != 0)
        throw std::invalid_argument("Use an even --size of at least two sites");
    cpu::Frame unit(n);
    unit.box = cpu::Box::orthorhombic(66.0 * n, 256, 256);
    for (int i = 0; i < n; ++i)
    {
        unit.span(kAtom_x)[i] = 66.0 * i - 2.0 * (i % 2);
        unit.span(kAtom_y)[i] = unit.span(kAtom_z)[i] = 0;
        unit.span(kAtom_tag)[i] = i + 1;
        unit.span(kAtom_atomic_number)[i] = i % 2 == 0 ? 6 : 14;
        unit.span(kAtom_mass)[i] = i % 2 == 0 ? 12.011 : 28.085;
    }
    cpu::vib::Phonon phonon(8, 1, 1);
    phonon.set_neighbor(cpu::NeighborList<>{96., 0.3, 1, 0, true});
    phonon.set_evaluator(cpu::PairLJCut{1., 50., 96.});
    phonon.set_threads(s.threads());
    phonon.build();
    const auto result = phonon.run(unit);
    std::vector<std::array<double, 3>> points;
    for (int i = -100; i <= 100; ++i)
        points.push_back({i / 200., 0, 0});
    cpu::vib::PhononDispersion path;
    path.set_qfrac(std::move(points));
    cpu::vib::PhononDispersionResult bands;
    const bool modes = s.variant() == "modes";
    auto compute = [&] {
        bands = path.compute(result.hessian, unit, result.na, result.nb, result.nc, result.acoustic_sum_rule, modes);
    };
    s.warmup(compute);
    s.measure(1, "path", compute);

    const auto dim = 3 * static_cast<std::size_t>(n);
    const auto count = path.qfrac().size();
    if (bands.frequencies_cm.size() != count || bands.polarizations.has_value() != modes ||
        bands.dynamical_matrices.has_value() != modes)
        throw std::runtime_error("Incomplete dispersion path");
    for (const auto& row : bands.frequencies_cm)
    {
        if (row.size() != dim || !std::ranges::is_sorted(row) ||
            !std::ranges::all_of(row, [](double w) { return std::isfinite(w); }))
            throw std::runtime_error("Invalid phonon spectrum");
    }
    s.check_invariant("time_reversal",
                      std::abs(bands.frequencies_cm.front().back() - bands.frequencies_cm.back().back()), 1e-10,
                      "cm^-1", "Equal upper branches at opposite zone boundaries");
    if (!modes)
        return;
    const auto& D = *bands.dynamical_matrices;
    const auto& V = *bands.polarizations;
    const std::array shape{count, dim, dim};
    if (D.shape() != shape || V.shape() != shape)
        throw std::runtime_error("Invalid mode dimensions");
    double skew = 0;
    double defect = 0;
    for (std::size_t q = 0; q < count; ++q)
    {
        for (std::size_t i = 0; i < dim; ++i)
        {
            for (std::size_t j = 0; j <= i; ++j)
            {
                std::complex<double> dot{};
                for (std::size_t k = 0; k < dim; ++k)
                    dot += std::conj(V(q, k, i)) * V(q, k, j);
                const auto diff = D(q, i, j) - std::conj(D(q, j, i));
                if (!std::isfinite(std::abs(diff)) || !std::isfinite(std::abs(dot)))
                    throw std::runtime_error("Nonfinite phonon modes");
                skew = std::max(skew, std::abs(diff));
                defect = std::max(defect, std::abs(dot - (i == j ? 1. : 0.)));
            }
        }
    }
    s.check_invariant("hermiticity", skew, 1e-14, "Ha/Bohr²/amu", "Hermitian dynamical matrices");
    s.check_invariant("orthonormality", defect, 1e-10, "1", "Orthonormal mass-weighted modes");
}
} // namespace
