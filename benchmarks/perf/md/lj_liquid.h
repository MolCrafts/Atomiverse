/// @brief Shared metal-unit LJ inputs for MD and L-BFGS residency measurements.
#pragma once
#include <cmath>
#include <optional>
#include <random>

#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"

namespace atv_perf::liquid
{
using namespace ATV;

// Argon-like LJ liquid in LAMMPS `units metal` (eV, Å, ps, g/mol, K, bar),
// started from a simple cubic lattice at 2x the target temperature: it melts
// within the warm-up, so the steady interval rebuilds.
constexpr double kEps = 0.0104, kSigma = 3.4, kCutoff = 8.5;
constexpr double kMass = 39.948;
constexpr double kTemperature = 120.0; // [K]
inline const units::UnitSystem kUnits = units::from_style("metal");

inline cpu::Frame make_liquid(int n_side, double density, bool charged, std::optional<int> depth = {})
{
    const int nz = depth.value_or(n_side);
    const int n = n_side * n_side * nz;
    const double box = std::cbrt(static_cast<double>(n_side) * n_side * n_side / density);
    const double spacing = box / static_cast<double>(n_side);
    cpu::Frame frame(n);
    std::mt19937_64 rng(20261029);
    std::normal_distribution<double> normal(0.0, 1.0);
    const double sigma_v =
        std::sqrt(kUnits.boltzmann_constant() * 2.0 * kTemperature / (kUnits.kinetic_energy.scale() * kMass));
    double p[3] = {};
    int i = 0;
    for (int ix = 0; ix < n_side; ++ix)
    {
        for (int iy = 0; iy < n_side; ++iy)
        {
            for (int iz = 0; iz < nz; ++iz, ++i)
            {
                frame.span(kAtom_x)[i] = (ix + 0.5) * spacing;
                frame.span(kAtom_y)[i] = (iy + 0.5) * spacing;
                frame.span(kAtom_z)[i] = (iz + 0.5) * spacing;
                frame.span(kAtom_mass)[i] = kMass;
                frame.span(kAtom_type)[i] = 0;
                frame.span(kAtom_tag)[i] = i;
                frame.span(kAtom_charge)[i] = charged ? ((ix + iy + iz) % 2 ? 0.5 : -0.5) : 0.0;
                const double v[3] = {normal(rng) * sigma_v, normal(rng) * sigma_v, normal(rng) * sigma_v};
                frame.span(kAtom_vx)[i] = v[0];
                frame.span(kAtom_vy)[i] = v[1];
                frame.span(kAtom_vz)[i] = v[2];
                for (int d = 0; d < 3; ++d)
                    p[d] += v[d];
            }
        }
    }
    for (int k = 0; k < n; ++k)
    { // equal masses: remove the COM velocity
        frame.span(kAtom_vx)[k] -= p[0] / n;
        frame.span(kAtom_vy)[k] -= p[1] / n;
        frame.span(kAtom_vz)[k] -= p[2] / n;
    }
    frame.box = cpu::Box::orthorhombic(box, box, nz == n_side ? box : nz * spacing);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
    return frame;
}

// The lattice start is a stationary point: displace every row.
inline cpu::Frame displaced(int side)
{
    auto f = make_liquid(side, 0.0177, false);
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> u(-0.4, 0.4);
    for (int i = 0; i < f.nlocal(); ++i)
    {
        f.span(kAtom_x)[i] += u(rng);
        f.span(kAtom_y)[i] += u(rng);
        f.span(kAtom_z)[i] += u(rng);
    }
    return f;
}

/// Time the same interval on both backends. Setup and retrieval are
/// included in both samples and cancel in the long-minus-short difference.
template <class Run>
void measure_lbfgs(Session& s, int side, Run&& run)
{
    constexpr BigInt kShort = 200;
    const BigInt steps = s.steps(400);
    auto measure = [&](BigInt budget) {
        const auto moves = run(budget);
        if (moves != budget)
        {
            throw std::runtime_error("L-BFGS stopped after " + std::to_string(moves) + " of " + std::to_string(budget) +
                                     " iterations (lower --steps)");
        }
    };
    s.measure_difference(
        static_cast<double>(steps), "iteration", [&] { measure(kShort); }, [&] { measure(kShort + steps); });
    s.metric("atoms", static_cast<double>(side) * side * side, "count");
    s.metric("moves", kShort + steps, "count");
}
} // namespace atv_perf::liquid
