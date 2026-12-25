/// @file tests/cuda/dynamics/nacl_parity.h
/// @brief The Tosi–Fumi NaCl model of `tests/cpu/dynamics/nacl_fixture.h`
///        mounted on the CPU and the CUDA MD drivers with the same
///        settings, tag-keyed comparison helpers, and the one-step
///        evaluation drivers (energy, forces, virial and the curvature the
///        configurational temperature samples) with the CPU run as oracle.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/dynamics/configurational_temperature.h"
#include "atomiverse/cpu/dynamics/fix_efield.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/coul_long.h"
#include "atomiverse/cpu/potentials/pair_born.h"
#include "atomiverse/cuda/dynamics/configurational_temperature.cuh"
#include "atomiverse/cuda/dynamics/fix_efield.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/longrange/ewald.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/coul_long.cuh"
#include "atomiverse/cuda/potentials/pair_born.cuh"
#include "cuda/precision_helpers.h"

#include "../../cpu/dynamics/nacl_fixture.h"
#include "virial_demand.cuh"

namespace nacl_parity {

using namespace ATV;

inline constexpr double kSkin = 0.5;      ///< [Å]; list cutoff 6.0 > L/2
inline constexpr double kAccuracy = 1e-6; ///< Ewald k-space accuracy

/// Which parts of the model a run mounts.
struct Terms {
    bool born = true;
    bool coulomb = true;   ///< CoulLong + KSpaceEwald
    bool tail = false;     ///< Born `pair_modify tail`
    double field = 0.0;    ///< E along x [V/Å]; 0: no FixEfield
    bool weighted = false; ///< Bond the first four tags and scale their shells.
};

inline std::vector<cuda::BornTypeCoeff> cuda_tosi_fumi() {
    std::vector<cuda::BornTypeCoeff> rows;
    for (const cpu::BornTypeCoeff& c : nacl_fixture::tosi_fumi())
        rows.push_back({c.type_i, c.type_j, c.A, c.rho, c.sigma, c.C, c.D});
    return rows;
}

inline void mount(cpu::md::MD& sim, const Terms& t) {
    using namespace nacl_fixture;
    sim.set_units("metal");
    sim.set_neighbor(cpu::md::NeighborList<>{kCut, kSkin});
    if (t.born)
        sim.set_evaluator(cpu::PairBorn{tosi_fumi(), kCut}
                              .set_energy_shift(false)
                              .set_tail_correction(t.tail));
    if (t.coulomb) {
        cpu::CoulLong pair{kAlpha, kCut};
        if (t.weighted)
            pair.set_special_bonds(0, 0.5, 0.75);
        sim.set_evaluator(std::move(pair));
        sim.set_evaluator(cpu::KSpaceEwald{kAlpha, kAccuracy});
    }
    // The force phase, where the Python `set_evaluator` puts it.
    if (t.field != 0.0)
        sim.set_evaluator(cpu::md::FixEfield{t.field, 0, 0});
}

inline void mount(cuda::md::MD& sim, const Terms& t) {
    using namespace nacl_fixture;
    sim.set_units("metal");
    sim.set_neighbor(cuda::NeighborList{kCut, kSkin});
    sim.on(md::Phase::post_force).add(cuda_parity::VirialDemand{}, -50);
    if (t.born)
        sim.set_evaluator(cuda::PairBorn{cuda_tosi_fumi(), kCut}
                              .set_energy_shift(false)
                              .set_tail_correction(t.tail));
    if (t.coulomb) {
        cuda::CoulLong pair{kAlpha, kCut};
        if (t.weighted)
            pair.set_special_bonds(0, 0.5, 0.75);
        sim.set_evaluator(std::move(pair));
        sim.set_evaluator(cuda::KSpaceEwald{kAlpha, kAccuracy});
    }
    if (t.field != 0.0)
        sim.set_evaluator(cuda::md::FixEfield{t.field, 0, 0});
}

/// One atom's state, keyed by tag (the CPU run may permute its rows).
struct Atom {
    std::array<double, 3> unwrapped, v, f;
};

inline std::map<std::int64_t, Atom> atoms(const cpu::Frame& f) {
    std::map<std::int64_t, Atom> out;
    const auto& h = f.box.cell();
    for (int i = 0; i < f.nlocal(); ++i) {
        Atom a;
        a.unwrapped = {f.span(kAtom_x)[i], f.span(kAtom_y)[i],
                       f.span(kAtom_z)[i]};
        for (int d = 0; d < 3; ++d)
            for (int b = 0; b < 3; ++b)
                a.unwrapped[d] +=
                    h(d, b) * static_cast<double>(f.span(kAtom_image)(i, b));
        a.v = {f.span(kAtom_vx)[i], f.span(kAtom_vy)[i], f.span(kAtom_vz)[i]};
        a.f = {f.span(kAtom_fx)[i], f.span(kAtom_fy)[i], f.span(kAtom_fz)[i]};
        out[f.span(kAtom_tag)[i]] = a;
    }
    return out;
}

/// Largest |got − want| of one per-atom vector field, relative to the
/// largest reference magnitude (a vacuous reference field fails).
inline double worst(const std::map<std::int64_t, Atom>& got,
                    const std::map<std::int64_t, Atom>& want,
                    std::array<double, 3> Atom::* field, const char* what) {
    double scale = 0.0, diff = 0.0;
    for (const auto& [tag, w] : want) {
        const Atom& g = got.at(tag);
        for (int d = 0; d < 3; ++d) {
            scale = std::max(scale, std::abs((w.*field)[d]));
            diff = std::max(diff, std::abs((g.*field)[d] - (w.*field)[d]));
        }
    }
    EXPECT_GT(scale, 0.0) << what << " is vacuous";
    return diff / scale;
}

// ── One-step evaluation drivers ───────────────────────────────────────────

/// Relative to the largest reference magnitude of each quantity. FP64: the
/// two backends differ by summation order and the fixed-point force grid.
// Steep inverse-power derivatives amplify coordinate rounding across the 64-ion
// sum.
inline constexpr double kTermTol =
    atv_test::tolerance<ATV::cuda::force_t>(1e-9, 12 * nacl_fixture::kN);
inline constexpr double kSampleStep = 1e-9; // [ps]

/// Per-atom curvature rows by tag: H·F, ∇²U, ∇ Σ∇²U.
struct Curvature {
    std::array<double, 3> hf, grad;
    double lap;
};

struct Evaluation {
    cpu::Frame frame;
    std::map<std::int64_t, Curvature> rows;
    double force_sq = 0, laplacian = 0, temperature = 0;
};

inline cpu::Frame sample_frame(const Terms& terms) {
    auto frame = nacl_fixture::nacl(1500.0, 3);
    if (terms.weighted) {
        for (int i = 1; i <= 3; ++i)
            frame.add_bond(i, i + 1, 0);
        frame.build_special_list();
    }
    return frame;
}

inline Evaluation evaluate_cpu(const Terms& terms) {
    Evaluation out{sample_frame(terms)};
    // Borrowed: declared first so that it outlives the driver.
    cpu::ConfigurationalTemperature observer;
    cpu::md::MD sim;
    mount(sim, terms);
    sim.set_observer_ref(observer);
    sim.set_integrator(cpu::md::VelocityVerlet{kSampleStep});
    sim.build();
    sim.run(out.frame, 1);
    const int n = out.frame.nlocal();
    const auto& a = observer.assembly();
    for (int i = 0; i < n; ++i) {
        Curvature c;
        for (int d = 0; d < 3; ++d) {
            c.hf[d] = a.hessian_force()[d * n + i];
            c.grad[d] = a.laplacian_gradient()[d * n + i];
        }
        c.lap = a.laplacian()[i];
        out.rows[out.frame.span(kAtom_tag)[i]] = c;
    }
    out.force_sq = observer.last().force_sq;
    out.laplacian = observer.last().laplacian;
    out.temperature = observer.last().temperature;
    return out;
}

inline std::vector<double> download(const double* device, int n) {
    std::vector<double> host(static_cast<std::size_t>(n));
    EXPECT_EQ(cudaMemcpy(host.data(), device, n * sizeof(double),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
}

inline Evaluation evaluate_cuda(const Terms& terms) {
    Evaluation out{sample_frame(terms)};
    // Borrowed: declared first so that it outlives the driver.
    cuda::ConfigurationalTemperature observer;
    cuda::md::MD sim;
    mount(sim, terms);
    sim.set_observer_ref(observer);
    sim.set_integrator(cuda::md::VelocityVerlet{kSampleStep});
    sim.build();
    sim.run(out.frame, 1);
    const int n = out.frame.nlocal();
    const cuda::CurvatureRows& r = observer.assembly().rows();
    const std::vector<double> h[3] = {download(r.hx, n), download(r.hy, n),
                                      download(r.hz, n)};
    const std::vector<double> g[3] = {download(r.gx, n), download(r.gy, n),
                                      download(r.gz, n)};
    const std::vector<double> lap = download(r.lap, n);
    for (int i = 0; i < n; ++i) {
        Curvature c;
        for (int d = 0; d < 3; ++d) {
            c.hf[d] = h[d][i];
            c.grad[d] = g[d][i];
        }
        c.lap = lap[i];
        out.rows[out.frame.span(kAtom_tag)[i]] = c;
    }
    out.force_sq = observer.last().force_sq;
    out.laplacian = observer.last().laplacian;
    out.temperature = observer.last().temperature;
    return out;
}

/// Largest deviation of one curvature field over the atoms, relative to
/// its largest reference magnitude.
template <class Get>
double worst_row(const Evaluation& got, const Evaluation& want, Get get,
                 const char* what) {
    double scale = 0.0, diff = 0.0;
    for (const auto& [tag, w] : want.rows) {
        const Curvature& g = got.rows.at(tag);
        for (int d = 0; d < 3; ++d) {
            scale = std::max(scale, std::abs(get(w, d)));
            diff = std::max(diff, std::abs(get(g, d) - get(w, d)));
        }
    }
    EXPECT_GT(scale, 0.0) << what << " is vacuous";
    return diff / scale;
}

/// @brief One sampling step of `terms` on both drivers: energy, pair energy,
///        forces and virial of the CUDA run match the CPU run.
inline void expect_energy_force_virial_match_cpu(const Terms& terms) {
    const Evaluation want = evaluate_cpu(terms);
    const Evaluation got = evaluate_cuda(terms);
    const auto g = atoms(got.frame);
    const auto w = atoms(want.frame);
    ASSERT_EQ(g.size(), w.size());
    EXPECT_LT(worst(g, w, &Atom::f, "force"), kTermTol);

    const double e_want = want.frame.meta.get(kEnergy);
    ASSERT_GT(std::abs(e_want), 1e-3) << "vacuous energy";
    EXPECT_NEAR(got.frame.meta.get(kEnergy), e_want,
                kTermTol * std::abs(e_want));
    const double pair_want = want.frame.meta.get(kEnergyPair);
    EXPECT_NEAR(got.frame.meta.get(kEnergyPair), pair_want,
                kTermTol * std::abs(e_want));

    const auto& sg = got.frame.meta.get(kStress);
    const auto& sw = want.frame.meta.get(kStress);
    double scale = 0.0;
    for (int k = 0; k < 6; ++k)
        scale = std::max(scale, std::abs(sw[k]));
    ASSERT_GT(scale, 1e-3) << "vacuous virial";
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(sg[k], sw[k], kTermTol * scale) << "virial " << k;
}

/// @brief One sampling step of `terms` on both drivers: the per-atom
///        curvature rows (H·F, Laplacian, Laplacian gradient) and the
///        configurational sums N, D and T_C of the CUDA
///        `ConfigurationalTemperature` match the CPU observer.
inline void expect_curvature_matches_cpu(const Terms& terms) {
    const Evaluation want = evaluate_cpu(terms);
    const Evaluation got = evaluate_cuda(terms);
    ASSERT_EQ(got.rows.size(), want.rows.size());
    EXPECT_LT(worst_row(
                  got, want, [](const Curvature& c, int d) { return c.hf[d]; },
                  "H·F"),
              kTermTol);
    EXPECT_LT(worst_row(
                  got, want, [](const Curvature& c, int) { return c.lap; },
                  "Laplacian"),
              kTermTol);
    // For pure Coulomb, the Laplacian vanishes off-site: the uncancelled
    // real-space tail scales as exp(-(alpha*cut)^2) relative to its summands.
    const double ac = nacl_fixture::kAlpha * nacl_fixture::kCut;
    const double grad_tol =
        terms.coulomb && !terms.born
            ? atv_test::tolerance<cuda::force_t>(kTermTol, std::exp(ac * ac))
            : kTermTol;
    EXPECT_LT(worst_row(
                  got, want,
                  [](const Curvature& c, int d) { return c.grad[d]; },
                  "Laplacian gradient"),
              grad_tol);
    ASSERT_GT(want.force_sq, 0.0);
    ASSERT_GT(std::abs(want.laplacian), 0.0);
    EXPECT_NEAR(got.force_sq, want.force_sq, kTermTol * want.force_sq);
    EXPECT_NEAR(got.laplacian, want.laplacian,
                kTermTol * std::abs(want.laplacian));
    EXPECT_NEAR(got.temperature, want.temperature,
                kTermTol * std::abs(want.temperature));
}

} // namespace nacl_parity
