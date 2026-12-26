/// @file tests/cpu/potentials/force_determinism_helpers.h
/// @brief Checks of a threaded force kernel, shared by test_pair_morse.cpp,
///        test_pair_lj_cut.cpp, test_pair_coul_cut.cpp, test_pair_dpd.cpp and
///        test_bond_harmonic.cpp.
///
/// A threaded `launch()` must be bit-reproducible run to run at a fixed
/// thread count (OMP 1 / 4 / 8): chunk-owned force slots and partial sums,
/// combined in chunk order (`md::ChunkForces`). And a pair style threaded by
/// `md::PairRowPartition` must give the one-thread result on a molecule with
/// an all-pairs half list — the case the partition exists for: row i holds
/// N-1-i partners, so a static split over rows gives the first thread most of
/// the work, and ghost rows the list never names must not be swept.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace atv_test {
namespace potentials {

inline constexpr int kDeterminismThreadCounts[] = {1, 4, 8};
inline constexpr int kDeterminismRepeats = 4;

/// @brief Jittered lattice of `n` atoms, spacing `a`, chained by bonds of
///        type 0.
inline ATV::cpu::Frame jittered_chain(int n, double a, double box) {
    using namespace ATV;
    cpu::Frame f(n);
    std::uint64_t s = 977;
    auto rnd = [&s] {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>(s >> 11) / 9007199254740992.0 - 0.5;
    };
    const int side = static_cast<int>(std::ceil(std::cbrt(n)));
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_x)[i] = a * (i % side) + 0.2 * a * rnd();
        f.span(kAtom_y)[i] = a * ((i / side) % side) + 0.2 * a * rnd();
        f.span(kAtom_z)[i] = a * (i / (side * side)) + 0.2 * a * rnd();
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_tag)[i] = i;
    }
    f.box = cpu::Box::cubic(box);
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    for (int i = 0; i + 1 < n; ++i)
        f.add_bond(i, i + 1, 0);
    return f;
}

/// @brief All-pairs half list over rows [0, n).
inline ATV::cpu::md::PairList all_pairs_half_list(int n) {
    ATV::cpu::md::PairList p;
    p.cutoff = std::numeric_limits<double>::infinity(); // complete graph
    p.inum = n;
    p.n_rows = n;
    p.ilist.resize(n);
    p.numneigh.resize(n);
    p.firstneigh.resize(n);
    for (int i = 0; i < n; ++i) {
        p.ilist[i] = i;
        p.firstneigh[i] = static_cast<int>(p.neighbors.size());
        for (int j = i + 1; j < n; ++j)
            p.neighbors.push_back(j);
        p.numneigh[i] = n - 1 - i;
    }
    p.total_pairs = static_cast<int>(p.neighbors.size());
    p.version = 1;
    return p;
}

struct ForceSnapshot {
    double energy = 0.0;
    double stress[6] = {};
    std::vector<double> fx, fy, fz;
    bool threaded = false; ///< forces went through the chunk slots

    bool operator==(const ForceSnapshot& o) const {
        for (int k = 0; k < 6; ++k)
            if (stress[k] != o.stress[k])
                return false;
        return energy == o.energy && fx == o.fx && fy == o.fy && fz == o.fz;
    }
};

/// @brief One launch of `pot` with a published chunk arena, flushed as the
///        end of a Runtime slot walk would; `pot` must already be built.
template <class Pot>
ForceSnapshot evaluate_with_arena(Pot& pot, ATV::cpu::Context& ctx,
                                  ATV::cpu::md::ChunkForces& arena,
                                  ATV::cpu::Frame& f) {
    using namespace ATV;
    const int rows = f.n_total();
    for (int i = 0; i < rows; ++i)
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    f.meta.get(kEnergy) = 0;
    for (int k = 0; k < 6; ++k)
        f.meta.get(kStress)[k] = 0;
    pot.launch({ctx, f, 0, 0, true, true});
    ForceSnapshot s;
    s.threaded = arena.pending();
    arena.flush();
    s.energy = f.meta.get(kEnergy);
    for (int k = 0; k < 6; ++k)
        s.stress[k] = f.meta.get(kStress)[k];
    s.fx.assign(f.span(kAtom_fx).data(), f.span(kAtom_fx).data() + rows);
    s.fy.assign(f.span(kAtom_fy).data(), f.span(kAtom_fy).data() + rows);
    s.fz.assign(f.span(kAtom_fz).data(), f.span(kAtom_fz).data() + rows);
    return s;
}

/// @brief Build `make()` at each thread count and require every repeat to
///        match the first launch bit for bit.
template <class Make>
void expect_launch_bit_reproducible(Make make, ATV::cpu::Frame& f,
                                    ATV::cpu::Context& ctx) {
#ifdef _OPENMP
    const int saved = omp_get_max_threads();
    const int saved_dynamic = omp_get_dynamic();
    omp_set_dynamic(0);
#endif
    for (const int threads : kDeterminismThreadCounts) {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#else
        if (threads > 1)
            continue;
#endif
        ATV::cpu::md::ChunkForces arena;
        ctx.md.chunk_forces = &arena;
        auto pot = make();
        pot.build({ctx, f});
        const ForceSnapshot first = evaluate_with_arena(pot, ctx, arena, f);
        EXPECT_EQ(first.threaded, threads > 1) << threads << " threads";
        EXPECT_NE(first.energy, 0.0);
        for (int rep = 1; rep < kDeterminismRepeats; ++rep)
            EXPECT_TRUE(evaluate_with_arena(pot, ctx, arena, f) == first)
                << threads << " threads, repeat " << rep;
        pot.destroy({ctx, f});
        ctx.md.chunk_forces = nullptr;
    }
#ifdef _OPENMP
    omp_set_num_threads(saved);
    omp_set_dynamic(saved_dynamic);
#endif
}

#ifdef _OPENMP
// ── Threaded pair kernels against one thread ──────────────────────────────

inline constexpr int kThreadedAtoms = 560;   // 156,520 all-pairs: threaded
inline constexpr int kThreadedGhosts = 2000; // rows no pair names

/// @brief A compact random-ish molecule: N atoms on a jittered lattice, two
///        LJ types, alternating charges, bonded in a chain so specials exist.
///        Extra ghost capacity rows that no pair names sit past N.
inline ATV::cpu::Frame threaded_molecule(int n, int ghosts) {
    using namespace ATV;
    cpu::Frame f(n);
    std::uint64_t s = 12345;
    auto rnd = [&s] {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>(s >> 11) / 9007199254740992.0 - 0.5;
    };
    const int side = static_cast<int>(std::ceil(std::cbrt(n)));
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_x)[i] = 1.6 * (i % side) + 0.3 * rnd();
        f.span(kAtom_y)[i] = 1.6 * ((i / side) % side) + 0.3 * rnd();
        f.span(kAtom_z)[i] = 1.6 * (i / (side * side)) + 0.3 * rnd();
        f.span(kAtom_mass)[i] = 12.0;
        f.span(kAtom_type)[i] = i % 2;
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_charge)[i] = (i % 2 ? -0.3 : 0.3) + 0.05 * rnd();
    }
    f.box = cpu::Box::cubic(200.0);
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    for (int i = 0; i + 1 < n; ++i)
        f.add_bond(i, i + 1, 0);
    f.build_special_list();
    f.grow(n + ghosts);
    f.set_nghost(ghosts);
    return f;
}

struct ThreadedResult {
    double energy;
    std::vector<double> fx, fy, fz;
};

/// @brief One launch of `make()` on `threads` threads, with a published chunk
///        arena flushed as the end of a slot walk would.
template <class Make>
ThreadedResult run_threaded(Make make, int threads, ATV::cpu::Frame f,
                            const ATV::cpu::md::PairList& pairs) {
    using namespace ATV;
    const int saved = omp_get_max_threads();
    omp_set_num_threads(threads);
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    // Threaded kernels scatter into the Runtime's chunk buffers; publish one
    // as a Runtime would, and flush it as the end of a slot walk would.
    cpu::md::ChunkForces arena;
    ctx.md.chunk_forces = &arena;
    auto pot = make();
    pot.build({ctx, f});
    f.meta.get(kEnergy) = 0;
    const int rows = f.n_total();
    for (int i = 0; i < rows; ++i)
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    pot.launch({ctx, f, 0, 0, true, true});
    arena.flush();
    pot.destroy({ctx, f});
    omp_set_num_threads(saved);
    ThreadedResult r{f.meta.get(kEnergy), {}, {}, {}};
    for (int i = 0; i < rows; ++i) {
        r.fx.push_back(f.span(kAtom_fx)[i]);
        r.fy.push_back(f.span(kAtom_fy)[i]);
        r.fz.push_back(f.span(kAtom_fz)[i]);
    }
    return r;
}

inline void expect_threaded_close(const ThreadedResult& a,
                                  const ThreadedResult& b) {
    EXPECT_NEAR(a.energy, b.energy, 1e-10 * std::abs(b.energy));
    ASSERT_EQ(a.fx.size(), b.fx.size());
    for (std::size_t i = 0; i < a.fx.size(); ++i) {
        EXPECT_NEAR(a.fx[i], b.fx[i], 1e-10);
        EXPECT_NEAR(a.fy[i], b.fy[i], 1e-10);
        EXPECT_NEAR(a.fz[i], b.fz[i], 1e-10);
    }
}
#endif

} // namespace potentials
} // namespace atv_test
