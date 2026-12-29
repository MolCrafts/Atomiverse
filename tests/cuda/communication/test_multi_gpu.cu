/// @file tests/cuda/communication/test_multi_gpu.cu
/// @brief Unit tests of `cuda::md::MultiGpu`
///        (cuda/communication/multi_gpu.cuh): `partition` / `gather`,
///        `build_halo` / `forward_comm` / `migrate`, the re-materialized
///        bonded tuples, and owned-atom force parity of the multi-GPU force
///        paths with a single-GPU run, and the phase sites of
///        `enable_profiling`. A test named `*On<Two|Four>Gpus` needs that
///        many devices and is registered only on a build configured for
///        them (`ATV_TEST_GPUS`, tests/CMakeLists.txt); every other test
///        runs on any device count.

#include <algorithm>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <gtest/gtest.h>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/communication/multi_gpu.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/longrange/kspace.cuh"
#include "atomiverse/cuda/potentials/pair.cuh"

using namespace ATV;

namespace
{

// ── Stub force families for the factory-dispatch test (force-infra-01 P1.5) ──
// Minimal cuda::Pair / cuda::KSpace subclasses that do no physics, only count
// how many times the engine dispatches their compute() — proving MultiGpu drives
// arbitrary force families polymorphically through the factory seam.
struct StubLaunchCounts
{
    static int pair;
    static int kspace;
    static void reset()
    {
        pair = 0;
        kspace = 0;
    }
};
int StubLaunchCounts::pair = 0;
int StubLaunchCounts::kspace = 0;

class StubPair : public cuda::Pair
{
  public:
    StubPair() : cuda::Pair(1.0) {}
    [[nodiscard]] std::string name() const override { return "stub-pair"; }

  protected:
    void compute(const cuda::LaunchContext& /*ctx*/) override { ++StubLaunchCounts::pair; }
};

class StubKSpace : public cuda::KSpace
{
  public:
    StubKSpace() = default;
    [[nodiscard]] std::string name() const override { return "stub-kspace"; }
    [[nodiscard]] cuda::LongRangeContract long_range_contract() const override
    {
        return {cuda::LongRangeRole::ReciprocalSpace, static_cast<AccReal>(0.3), static_cast<AccReal>(0),
                static_cast<AccReal>(0)};
    }

  protected:
    void compute(const cuda::LaunchContext& /*ctx*/) override { ++StubLaunchCounts::kspace; }
};

// 4x4x4 grid of atoms in a cubic box, deterministic tags 0..63.
cpu::Frame make_grid(double L)
{
    const int s = 4;
    const int n = s * s * s;
    cpu::Frame f(n);
    f.box.set_cell(Mat3::cubic(L));
    double sp = L / s;
    int idx = 0;
    for (int ix = 0; ix < s; ++ix)
    {
        for (int iy = 0; iy < s; ++iy)
        {
            for (int iz = 0; iz < s; ++iz)
            {
                f.span(kAtom_x)[idx] = (ix + 0.5) * sp;
                f.span(kAtom_y)[idx] = (iy + 0.5) * sp;
                f.span(kAtom_z)[idx] = (iz + 0.5) * sp;
                f.span(kAtom_vx)[idx] = 0.01 * idx;
                f.span(kAtom_mass)[idx] = 1.0;
                f.span(kAtom_type)[idx] = 0;
                f.span(kAtom_tag)[idx] = idx;
                ++idx;
            }
        }
    }
    return f;
}

// 4x4x4 grid + bonds & angles along each x-row (x-adjacent atoms). Bonds run
// along x, so any x-direction domain split makes some of them cross-GPU — the
// case the re-materialization tag→local resolve must handle.
cpu::Frame make_bonded_grid(double L)
{
    cpu::Frame f = make_grid(L);
    const int s = 4;
    // add_bond/add_angle resolve tags through the tag→local map; build it first.
    f.rebuild_tag_index(0, f.nlocal());
    auto tag_of = [&](int ix, int iy, int iz) { return (ix * s + iy) * s + iz; };
    for (int iy = 0; iy < s; ++iy)
    {
        for (int iz = 0; iz < s; ++iz)
        {
            for (int ix = 0; ix < s - 1; ++ix)
                f.add_bond(tag_of(ix, iy, iz), tag_of(ix + 1, iy, iz), 0);
            for (int ix = 1; ix < s - 1; ++ix)
                f.add_angle(tag_of(ix - 1, iy, iz), tag_of(ix, iy, iz), tag_of(ix + 1, iy, iz), 0);
            for (int ix = 1; ix < s - 2; ++ix)
            {
                f.add_dihedral(tag_of(ix - 1, iy, iz), tag_of(ix, iy, iz), tag_of(ix + 1, iy, iz),
                               tag_of(ix + 2, iy, iz), 0);
            }
        }
    }
    f.build_special_list();
    return f;
}
} // namespace

// multigpu-bonded P2.4/P2.5: after partition + halo, the per-subdomain flat
// bond lists re-materialized from per-atom topology (partner tags resolved to
// local/ghost rows) must, mapped back to global tags, exactly reproduce the
// single global bond set — each bond owned by exactly one GPU, none dropped.
TEST(MultiGpu, RebuildBondedTuplesReproducesGlobalBondSetOnTwoGpus)
{
    cuda::md::MultiGpu mg;
    ASSERT_GE(mg.count(), 2) << "cross-boundary bonds need two subdomains";
    auto g = make_bonded_grid(12.0); // x-bond length = spacing 3.0
    mg.partition(g);
    mg.build_halo(3.5); // ghost shell covers the 3.0 cross-split bond
    mg.rebuild_bonded_tuples();

    // Reference: every bond once, from the global owner-filtered per-atom store.
    std::set<std::pair<long long, long long>> ref;
    for (int i = 0; i < g.nlocal(); ++i)
    {
        for (int m = 0; m < g.span(kAtom_num_bond)[i]; ++m)
        {
            long long a = g.span(kAtom_tag)[i];
            long long b = g.span(kAtom_bond_atom)(i, m);
            ref.insert({std::min(a, b), std::max(a, b)});
        }
    }
    ASSERT_FALSE(ref.empty());

    // Union over GPUs of re-materialized bonds, local rows mapped back to tags.
    std::set<std::pair<long long, long long>> got;
    for (int s = 0; s < mg.count(); ++s)
    {
        const auto& F = mg.frame(s);
        // n_local / n_ghost wait for the device; the tuple count is
        // device-resident (the host count is the reserve).
        const int nall = mg.n_local(s) + mg.n_ghost(s);
        int nb = 0;
        ASSERT_EQ(cudaSuccess, cudaMemcpy(&nb, F.bonds.n_bonds, sizeof(int), cudaMemcpyDefault));
        if (nb == 0)
            continue;
        std::vector<int> ai(nb);
        std::vector<int> aj(nb);
        std::vector<long long> tags(nall);
        // UVA (cudaMemcpyDefault) infers the owning device — no set_device.
        cudaMemcpy(ai.data(), F.bonds.atomi, nb * sizeof(int), cudaMemcpyDefault);
        cudaMemcpy(aj.data(), F.bonds.atomj, nb * sizeof(int), cudaMemcpyDefault);
        cudaMemcpy(tags.data(), F.atoms.tag, nall * sizeof(long long), cudaMemcpyDefault);
        for (int k = 0; k < nb; ++k)
        {
            long long a = tags[ai[k]];
            long long b = tags[aj[k]];
            got.insert({std::min(a, b), std::max(a, b)});
        }
    }
    // Diagnostics: report set sizes + a few mismatches before the hard check.
    std::cerr << "[diag] ref=" << ref.size() << " got=" << got.size() << "\n";
    int shown = 0;
    for (const auto& p : ref)
    {
        if (!got.contains(p) && shown++ < 8)
            std::cerr << "[diag] in ref, MISSING from got: (" << p.first << "," << p.second << ")\n";
    }
    shown = 0;
    for (const auto& p : got)
    {
        if (!ref.contains(p) && shown++ < 8)
            std::cerr << "[diag] in got, EXTRA vs ref: (" << p.first << "," << p.second << ")\n";
    }
    EXPECT_EQ(got, ref); // no dropped cross-GPU bonds, no duplicates
}

// multigpu-bonded-03/04: cross-GPU BondHarmonic + AngleHarmonic +
// DihedralMultiHarmonic. The total bonded force on each owned atom (and on ghost
// partners, then reverse_comm'd home) plus the total bonded energy must match a
// single-GPU run. Cross-GPU bonds/angles/dihedrals exercise the ghost-deposit +
// reverse_comm path for all three tuple types.
TEST(MultiGpu, ComputeBondedForcesMatchesSingleGpuOnTwoGpus)
{
    cuda::md::MultiGpu mg; // all visible GPUs
    ASSERT_GE(mg.count(), 2) << "cross-boundary bonds need two subdomains";
    auto g = make_bonded_grid(12.0); // x-bond length 3.0
    const std::vector<double> K{100.0};
    const std::vector<double> r0{2.0}; // stretched (force nonzero)
    const std::vector<double> aK{50.0};
    const std::vector<double> aT{109.5};
    const std::vector<std::array<double, 5>> dC{{1.0, 0.5, -0.3, 0.2, 0.1}};

    auto run = [&](cuda::md::MultiGpu& m, cpu::Frame& out, double& e) {
        m.partition(g);
        m.setup_force_engine(3.5, 0.0,
                             1.0); // ctx box/stream; LJ unused (eps 0)
        m.setup_bonded(K, r0, aK, aT, dC);
        m.build_halo(3.5);         // ghosts cover the 3.0 bond
        m.rebuild_bonded_tuples(); // resolve partners to local/ghost rows
        m.compute_bonded_forces(); // zero → bond (owned+ghost) → reverse_comm
        m.gather_forces(out);      // owned bond forces by tag (out pre-sized)
        e = m.bonded_energy();
    };

    cpu::Frame fmulti(g.nlocal());
    cpu::Frame fref(g.nlocal());
    double emulti = 0;
    double eref = 0;
    run(mg, fmulti, emulti);
    {
        cuda::md::MultiGpu mg1(1); // single-GPU reference (no ghosts/reverse)
        run(mg1, fref, eref);
    }

    std::cerr << "[diag] bond E: multi=" << emulti << " ref=" << eref << "\n";
    EXPECT_NEAR(emulti, eref, 1e-3 * std::abs(eref) + 1e-3);
    for (int i = 0; i < g.nlocal(); ++i)
    {
        EXPECT_NEAR(fmulti.span(kAtom_fx)[i], fref.span(kAtom_fx)[i], 0.2) << "fx atom " << i;
        EXPECT_NEAR(fmulti.span(kAtom_fy)[i], fref.span(kAtom_fy)[i], 0.2) << "fy atom " << i;
        EXPECT_NEAR(fmulti.span(kAtom_fz)[i], fref.span(kAtom_fz)[i], 0.2) << "fz atom " << i;
    }
}

// multigpu-bonded-04 P4.3/P4.4: full PE = LJ (special-bonds excluded) + bonded.
// The combined per-atom force and total energy on 2/4 GPUs must match a 1-GPU
// run — exercises cross-GPU special-bonds exclusion (1-2 partner is a ghost on
// the owner) together with the cross-GPU bonded forces.
TEST(MultiGpu, ComputeForcesMatchesSingleGpuWithSpecialBondsOnTwoGpus)
{
    cuda::md::MultiGpu mg;
    ASSERT_GE(mg.count(), 2) << "cross-boundary topology needs two subdomains";
    auto g = make_bonded_grid(12.0);
    const std::vector<double> K{100.0};
    const std::vector<double> r0{2.0};
    const std::vector<double> aK{50.0};
    const std::vector<double> aT{109.5};
    const std::vector<std::array<double, 5>> dC{{1.0, 0.5, -0.3, 0.2, 0.1}};

    auto run = [&](cuda::md::MultiGpu& m, cpu::Frame& out, double& e) {
        m.partition(g);
        m.setup_force_engine(5.0, 0.1,
                             2.0); // real LJ; halo 5.0+skin covers bonds
        m.setup_bonded(K, r0, aK, aT, dC);
        m.enable_special_bonds();
        m.reneighbor();     // halo + re-materialize + exclusion CSR + nlist
        m.compute_forces(); // LJ (excluded) + bonded, single reverse_comm
        m.gather_forces(out);
        e = m.bonded_energy(); // total PE here
    };

    cpu::Frame fmulti(g.nlocal());
    cpu::Frame fref(g.nlocal());
    double emulti = 0;
    double eref = 0;
    run(mg, fmulti, emulti);
    {
        cuda::md::MultiGpu mg1(1);
        run(mg1, fref, eref);
    }

    std::cerr << "[diag] full PE: multi=" << emulti << " ref=" << eref << "\n";
    EXPECT_NEAR(emulti, eref, 1e-3 * std::abs(eref) + 1e-3);
    for (int i = 0; i < g.nlocal(); ++i)
    {
        EXPECT_NEAR(fmulti.span(kAtom_fx)[i], fref.span(kAtom_fx)[i], 0.5) << "fx atom " << i;
        EXPECT_NEAR(fmulti.span(kAtom_fy)[i], fref.span(kAtom_fy)[i], 0.5) << "fy atom " << i;
        EXPECT_NEAR(fmulti.span(kAtom_fz)[i], fref.span(kAtom_fz)[i], 0.5) << "fz atom " << i;
    }
}

// Owned-row pair gating: ghost rows must carry ONLY bonded deposits when
// reverse_comm ships them home. With zero-strength bonds the total energy is
// pure LJ and every cross-boundary pair is live, exposing the historical
// double-count (ghost-row LJ forces scatter-added onto owners ≈ 2x boundary
// force; cross-boundary pair energy counted on both GPUs). The bonded-grid
// FullPotentialParity test cannot see this — its bond energy dominates the
// 1e-3 relative band — so this one pins the LJ-only parity TIGHT.
TEST(MultiGpu, ComputeForcesCountsCrossBoundaryLjPairsOnceOnTwoGpus)
{
    cuda::md::MultiGpu mg;
    ASSERT_GE(mg.count(), 2) << "cross-boundary pairs need two subdomains";
    auto g = make_bonded_grid(12.0);
    const std::vector<double> K{0.0};
    const std::vector<double> r0{2.0}; // zero bonds ⇒ energy is pure LJ

    auto run = [&](cuda::md::MultiGpu& m, cpu::Frame& out, double& e) {
        m.partition(g);
        m.setup_force_engine(5.0, 0.1,
                             2.0); // spacing-3.0 grid: many live pairs
        m.setup_bonded(K, r0);     // no special bonds: LJ unexcluded
        m.reneighbor();
        m.compute_forces(); // LJ owned-rows + (zero) bonded + reverse_comm
        m.gather_forces(out);
        e = m.bonded_energy(); // total PE — here pure LJ
    };

    cpu::Frame fmulti(g.nlocal());
    cpu::Frame fref(g.nlocal());
    double emulti = 0;
    double eref = 0;
    run(mg, fmulti, emulti);
    {
        cuda::md::MultiGpu mg1(1); // no ghosts → trusted reference
        run(mg1, fref, eref);
    }

    std::cerr << "[diag] pure-LJ PE: multi=" << emulti << " ref=" << eref << "\n";
    ASSERT_NE(eref, 0.0);
    EXPECT_NEAR(emulti, eref, 1e-5 * std::abs(eref));
    for (int i = 0; i < g.nlocal(); ++i)
    {
        EXPECT_NEAR(fmulti.span(kAtom_fx)[i], fref.span(kAtom_fx)[i], 2e-3) << "fx atom " << i;
        EXPECT_NEAR(fmulti.span(kAtom_fy)[i], fref.span(kAtom_fy)[i], 2e-3) << "fy atom " << i;
        EXPECT_NEAR(fmulti.span(kAtom_fz)[i], fref.span(kAtom_fz)[i], 2e-3) << "fz atom " << i;
    }
}

// force-infra-01 P1.5: the engine composes force families by abstract base via
// caller-injected factories. Inject a stub cuda::Pair and a stub cuda::KSpace
// and assert compute_forces() dispatches each once per subdomain — proving
// MultiGpu is potential-agnostic (no hardcoded PairLJCut, and a KSpace slot).
TEST(MultiGpu, ComputeForcesDispatchesInjectedForceFamilies)
{
    cuda::md::MultiGpu mg; // works on any GPU count (single-GPU included)
    auto g = make_bonded_grid(12.0);
    const std::vector<double> K{100.0};
    const std::vector<double> r0{2.0};

    mg.partition(g);
    // Custom pair factory (stub) instead of the default PairLJCut.
    mg.setup_force_engine(3.5, 0.1, 2.0, std::nullopt, [] { return std::make_unique<StubPair>(); });
    // Optional reciprocal family: a stub KSpace per subdomain.
    mg.set_kspace([] { return std::make_unique<StubKSpace>(); });
    mg.setup_bonded(K,
                    r0); // real harmonic bond (exercises the rest of the path)
    mg.reneighbor();

    StubLaunchCounts::reset();
    mg.compute_forces();

    // One stub-pair and one stub-kspace launch per subdomain.
    EXPECT_EQ(StubLaunchCounts::pair, mg.count());
    EXPECT_EQ(StubLaunchCounts::kspace, mg.count());
}

TEST(MultiGpu, GatherRoundTripsPartitionedState)
{
    auto g = make_grid(12.0);
    cuda::md::MultiGpu mg;
    mg.partition(g);

    cpu::Frame out(g.nlocal());
    for (int i = 0; i < g.nlocal(); ++i)
        out.span(kAtom_tag)[i] = i;
    mg.gather(out);

    // The round trip follows the configured CUDA storage precision.
    // Non-binary inputs may round when pos_t / mixed_t is float.
    for (int i = 0; i < g.nlocal(); ++i)
    {
        EXPECT_NEAR(out.span(kAtom_x)[i], g.span(kAtom_x)[i], 1e-5) << "atom " << i;
        EXPECT_NEAR(out.span(kAtom_y)[i], g.span(kAtom_y)[i], 1e-5);
        EXPECT_NEAR(out.span(kAtom_z)[i], g.span(kAtom_z)[i], 1e-5);
        EXPECT_NEAR(out.span(kAtom_vx)[i], g.span(kAtom_vx)[i], 1e-5);
    }
}

TEST(MultiGpu, BuildHaloDeliversNeighborSlabGhostsOnTwoGpus)
{
    // 2-GPU x-split (dims {2,1,1}); a single forward halo pass is complete.
    cuda::md::MultiGpu mg(2);
    ASSERT_EQ(mg.count(), 2);

    auto g = make_grid(12.0);                                     // grid coords 1.5/4.5/7.5/10.5
    mg.partition(g);                                              // creates the SpatialGrid
    ASSERT_EQ(mg.domain().dims(), (std::array<int, 3>{2, 1, 1})); // boundary at x = 6
    mg.build_halo(3.0);                                           // cutoff 3.0

    // Each slab owns 32 atoms; boundary atoms within 3.0 of x=0/6/12 are sent
    // both ways, so each side receives the other's near-boundary atoms.
    EXPECT_GT(mg.n_ghost(0), 0);
    EXPECT_EQ(mg.n_ghost(0), mg.n_ghost(1)); // symmetric exchange

    // Ghosts on slab 0 must be slab-1 atoms (x in [6,12)); on slab 1, x in [0,6).
    for (int slot = 0; slot < 2; ++slot)
    {
        const auto& f = mg.frame(slot);
        int ng = mg.n_ghost(slot);
        std::vector<cuda::pos_t> gx(ng);
        cudaSetDevice(mg.devices().device_id(slot));
        cudaMemcpy(gx.data(), f.atoms.x + mg.n_local(slot), ng * sizeof(cuda::pos_t), cudaMemcpyDeviceToHost);
        for (int k = 0; k < ng; ++k)
        {
            if (slot == 0)
            {
                EXPECT_GE(gx[k], 6.0f) << "slab0 ghost should be slab1 atom";
            }
            else
            {
                EXPECT_LT(gx[k], 6.0f) << "slab1 ghost should be slab0 atom";
            }
        }
    }
}

namespace
{
// Shift the x-coordinate of every owned atom by `delta` (test helper for
// forward_comm: emulates one integration step moving the owners, so it
// reconstructs and re-splits the stored coordinate like an integrator).
__global__ void shift_owned_x(ATV::cuda::pos_t* x, ATV::cuda::pos_t* x_corr, int n_local, ATV::cuda::mixed_t delta)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_local)
        ATV::cuda::store_position(x, x_corr, i, ATV::cuda::load_position(x, x_corr, i) + delta);
}
} // namespace

TEST(MultiGpu, ForwardCommRefreshesGhostPositionsOnTwoGpus)
{
    // build_halo establishes the ghost SET + a gather plan; forward_comm then
    // refreshes only ghost POSITIONS from the current owners. Moving every
    // owned atom by a fixed delta in x must move every ghost by the same delta
    // (a ghost is a copy of some owner), with y/z and the ghost count unchanged.
    cuda::md::MultiGpu mg(2);
    ASSERT_EQ(mg.count(), 2);
    auto g = make_grid(12.0);
    mg.partition(g);
    mg.build_halo(3.0);

    // Ghosts carry the primary (force-path) coordinate only.
    auto read_ghosts = [&](int slot, std::vector<cuda::pos_t>& gx, std::vector<cuda::pos_t>& gy,
                           std::vector<cuda::pos_t>& gz) {
        int ng = mg.n_ghost(slot);
        gx.resize(ng);
        gy.resize(ng);
        gz.resize(ng);
        const auto& f = mg.frame(slot);
        int off = mg.n_local(slot);
        cudaSetDevice(mg.devices().device_id(slot));
        cudaMemcpy(gx.data(), f.atoms.x + off, ng * sizeof(cuda::pos_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(gy.data(), f.atoms.y + off, ng * sizeof(cuda::pos_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(gz.data(), f.atoms.z + off, ng * sizeof(cuda::pos_t), cudaMemcpyDeviceToHost);
    };

    std::vector<std::vector<cuda::pos_t>> bx(2);
    std::vector<std::vector<cuda::pos_t>> by(2);
    std::vector<std::vector<cuda::pos_t>> bz(2);
    for (int s = 0; s < 2; ++s)
        read_ghosts(s, bx[s], by[s], bz[s]);

    const auto delta = static_cast<cuda::mixed_t>(0.123);
    for (int s = 0; s < 2; ++s)
    {
        int nl = mg.n_local(s);
        cudaSetDevice(mg.devices().device_id(s));
        int block = 128;
        int grid = (nl + block - 1) / block;
        shift_owned_x<<<grid, block>>>(mg.frame(s).atoms.x, mg.frame(s).atoms.x_corr, nl, delta);
    }
    mg.forward_comm();

    for (int s = 0; s < 2; ++s)
    {
        std::vector<cuda::pos_t> ax;
        std::vector<cuda::pos_t> ay;
        std::vector<cuda::pos_t> az;
        read_ghosts(s, ax, ay, az);
        ASSERT_EQ(ax.size(), bx[s].size()) << "ghost count changed on slot " << s;
        for (size_t k = 0; k < ax.size(); ++k)
        {
            EXPECT_NEAR(ax[k], bx[s][k] + delta, 1e-5) << "slot " << s << " k " << k;
            EXPECT_NEAR(ay[k], by[s][k], 1e-5);
            EXPECT_NEAR(az[k], bz[s][k], 1e-5);
        }
    }
}

TEST(MultiGpu, ComputeLjBruteforceMatchesSingleGpuOnTwoGpus)
{
    // The crux of multi-GPU correctness: an owned atom must feel the SAME LJ
    // force whether the system runs on one GPU or is split across GPUs with a
    // halo. Same brute-force kernel both ways; only the atom set in each owned
    // atom's loop differs (single: all; multi: owned+ghost). With halo cutoff
    // == LJ cutoff, the ghost set captures every cross-boundary neighbor, so
    // the per-atom force sums are identical (up to float summation order).
    auto g = make_grid(12.0); // spacing 3.0
    const int n = g.nlocal();
    // Break the perfect-lattice symmetry (else neighbor forces cancel to ~0
    // and the parity check is vacuous). Deterministic per-atom jitter.
    for (int i = 0; i < n; ++i)
    {
        g.span(kAtom_x)[i] += 0.4 * std::sin(0.7 * i + 0.1);
        g.span(kAtom_y)[i] += 0.4 * std::sin(1.3 * i + 0.2);
        g.span(kAtom_z)[i] += 0.4 * std::sin(1.9 * i + 0.3);
    }
    const double cut = 3.5;
    const double eps = 1.0;
    const double sig = 2.5;

    cuda::md::MultiGpu mg(2);
    ASSERT_EQ(mg.count(), 2);

    cpu::Frame ref(n);
    for (int i = 0; i < n; ++i)
        ref.span(kAtom_tag)[i] = i;
    {
        cuda::md::MultiGpu mg1(1); // whole system on one GPU
        mg1.partition(g);
        mg1.build_halo(cut); // no ghosts (self-neighbors skipped)
        mg1.compute_lj_bruteforce(cut, eps, sig);
        mg1.gather_forces(ref);
    }

    mg.partition(g);
    mg.build_halo(cut);
    mg.compute_lj_bruteforce(cut, eps, sig);
    cpu::Frame mf(n);
    for (int i = 0; i < n; ++i)
        mf.span(kAtom_tag)[i] = i;
    mg.gather_forces(mf);

    double maxabs = 0;
    for (int i = 0; i < n; ++i)
        maxabs = std::max(maxabs, std::abs(ref.span(kAtom_fx)[i]));
    EXPECT_GT(maxabs, 1e-3) << "reference forces should be nonzero";
    for (int i = 0; i < n; ++i)
    {
        EXPECT_NEAR(mf.span(kAtom_fx)[i], ref.span(kAtom_fx)[i], 1e-3) << "atom " << i;
        EXPECT_NEAR(mf.span(kAtom_fy)[i], ref.span(kAtom_fy)[i], 1e-3) << "atom " << i;
        EXPECT_NEAR(mf.span(kAtom_fz)[i], ref.span(kAtom_fz)[i], 1e-3) << "atom " << i;
    }
}

namespace
{
// s x s x s grid in a cubic box of edge L, deterministic tags.
cpu::Frame make_grid_n(int s, double L)
{
    const int n = s * s * s;
    cpu::Frame f(n);
    f.box.set_cell(Mat3::cubic(L));
    double sp = L / s;
    int idx = 0;
    for (int ix = 0; ix < s; ++ix)
    {
        for (int iy = 0; iy < s; ++iy)
        {
            for (int iz = 0; iz < s; ++iz)
            {
                f.span(kAtom_x)[idx] = (ix + 0.5) * sp;
                f.span(kAtom_y)[idx] = (iy + 0.5) * sp;
                f.span(kAtom_z)[idx] = (iz + 0.5) * sp;
                f.span(kAtom_mass)[idx] = 1.0;
                f.span(kAtom_type)[idx] = 0;
                f.span(kAtom_tag)[idx] = idx;
                ++idx;
            }
        }
    }
    return f;
}
} // namespace

TEST(MultiGpu, BuildHaloSendsOverlapBandOnceOnTwoGpus)
{
    // Regression for the dims==2 double-send bug: along an axis split into
    // exactly 2 subdomains, both faces point to the SAME neighbor (periodic
    // self-pair). An atom in the overlap band (within cutoff of BOTH shared
    // boundaries) used to be sent TWICE, and the min-image force kernel then
    // counted it twice -> doubled force. Here spacing 2.0 with cutoff 4.5 puts
    // many atoms in the overlap band AND makes them genuine cross-boundary
    // neighbors, so the bug would break parity. The dedup (mode=2 single send)
    // restores it.
    auto g = make_grid_n(6, 16.0); // box/2 = 8; slab width 8, overlap band [3.5,4.5]
    const int n = g.nlocal();      // spacing 2.667 > sigma -> gentle forces
    for (int i = 0; i < n; ++i)
    {
        g.span(kAtom_x)[i] += 0.3 * std::sin(0.7 * i + 0.1);
        g.span(kAtom_y)[i] += 0.3 * std::sin(1.3 * i + 0.2);
        g.span(kAtom_z)[i] += 0.3 * std::sin(1.9 * i + 0.3);
    }
    const double cut = 4.5;
    const double eps = 1.0;
    const double sig = 2.5;

    cuda::md::MultiGpu mg(2);
    ASSERT_EQ(mg.count(), 2);

    cpu::Frame ref(n);
    for (int i = 0; i < n; ++i)
        ref.span(kAtom_tag)[i] = i;
    {
        cuda::md::MultiGpu mg1(1);
        mg1.partition(g, 4.0); // generous ghost headroom for the dense band
        mg1.build_halo(cut);
        mg1.compute_lj_bruteforce(cut, eps, sig);
        mg1.gather_forces(ref);
    }

    mg.partition(g, 4.0);
    ASSERT_EQ(mg.domain().dims(), (std::array<int, 3>{2, 1, 1}));
    mg.build_halo(cut);
    cpu::Frame mf(n);
    for (int i = 0; i < n; ++i)
        mf.span(kAtom_tag)[i] = i;
    mg.compute_lj_bruteforce(cut, eps, sig);
    mg.gather_forces(mf);

    double maxabs = 0;
    for (int i = 0; i < n; ++i)
        maxabs = std::max(maxabs, std::abs(ref.span(kAtom_fx)[i]));
    EXPECT_GT(maxabs, 1e-3) << "reference forces should be nonzero";
    for (int i = 0; i < n; ++i)
    {
        EXPECT_NEAR(mf.span(kAtom_fx)[i], ref.span(kAtom_fx)[i], 2e-3) << "atom " << i;
        EXPECT_NEAR(mf.span(kAtom_fy)[i], ref.span(kAtom_fy)[i], 2e-3) << "atom " << i;
        EXPECT_NEAR(mf.span(kAtom_fz)[i], ref.span(kAtom_fz)[i], 2e-3) << "atom " << i;
    }
}

namespace
{

struct ClusterParityCase
{
    cpu::Frame g;
    cpu::Frame ref;
    static constexpr double cut = 5.0, eps = 1.0, sig = 2.5;
    ClusterParityCase()
    {
        g = make_grid_n(8, 24.0); // 512 atoms, spacing 3.0
        const int n = g.nlocal();
        for (int i = 0; i < n; ++i)
        {
            g.span(kAtom_x)[i] += 0.4 * std::sin(0.7 * i + 0.1);
            g.span(kAtom_y)[i] += 0.4 * std::sin(1.3 * i + 0.2);
            g.span(kAtom_z)[i] += 0.4 * std::sin(1.9 * i + 0.3);
        }

        // Reference: single-GPU cluster path.
        ref = cpu::Frame(n);
        for (int i = 0; i < n; ++i)
            ref.span(kAtom_tag)[i] = i;
        {
            cuda::md::MultiGpu mg1(1);
            mg1.partition(g, 2.0);
            mg1.setup_force_engine(cut, eps, sig);
            mg1.reneighbor();
            mg1.compute_lj_nlist();
            mg1.gather_forces(ref);
        }
    }
};

} // namespace

TEST(MultiGpu, ComputeLjNlistMatchesBruteforceOnSingleGpu)
{
    ClusterParityCase data;
    const auto& g = data.g;
    const auto& ref = data.ref;
    const int n = g.nlocal();
    const double cut = ClusterParityCase::cut;
    const double eps = ClusterParityCase::eps;
    const double sig = ClusterParityCase::sig;
    // Sanity: single-GPU brute force should roughly agree with the cluster path.
    cpu::Frame bf(n);
    for (int i = 0; i < n; ++i)
        bf.span(kAtom_tag)[i] = i;
    {
        cuda::md::MultiGpu mg1(1);
        mg1.partition(g, 2.0);
        mg1.build_halo(cut);
        mg1.compute_lj_bruteforce(cut, eps, sig);
        mg1.gather_forces(bf);
    }
    double maxabs = 0;
    double maxdiff_bf = 0;
    for (int i = 0; i < n; ++i)
    {
        maxabs = std::max(maxabs, std::abs(ref.span(kAtom_fx)[i]));
        maxdiff_bf = std::max(maxdiff_bf, std::abs(ref.span(kAtom_fx)[i] - bf.span(kAtom_fx)[i]));
    }
    EXPECT_GT(maxabs, 1e-2) << "reference forces should be nonzero";
    EXPECT_LT(maxdiff_bf, 5e-2) << "cluster path should match brute force";

    std::printf("single_gpu_cluster_bruteforce max_abs_fx=%.17g "
                "maxdiff_fx=%.17g tolerance=0.05\n",
                maxabs, maxdiff_bf);
}

TEST(MultiGpu, ComputeLjNlistMatchesSingleGpuOnTwoGpus)
{
    cuda::md::MultiGpu mg(2);
    ASSERT_EQ(mg.count(), 2);
    ClusterParityCase data;
    const auto& g = data.g;
    const auto& ref = data.ref;
    const int n = g.nlocal();
    const double cut = ClusterParityCase::cut;
    const double eps = ClusterParityCase::eps;
    const double sig = ClusterParityCase::sig;
    mg.partition(g, 2.0);
    mg.setup_force_engine(cut, eps, sig);
    mg.reneighbor();
    mg.compute_lj_nlist();
    cpu::Frame mf(n);
    for (int i = 0; i < n; ++i)
        mf.span(kAtom_tag)[i] = i;
    mg.gather_forces(mf);

    for (int i = 0; i < n; ++i)
    {
        EXPECT_NEAR(mf.span(kAtom_fx)[i], ref.span(kAtom_fx)[i], 2e-3) << "atom " << i;
        EXPECT_NEAR(mf.span(kAtom_fy)[i], ref.span(kAtom_fy)[i], 2e-3) << "atom " << i;
        EXPECT_NEAR(mf.span(kAtom_fz)[i], ref.span(kAtom_fz)[i], 2e-3) << "atom " << i;
    }
}

TEST(MultiGpu, BuildHaloCascadesCornerGhostsOnFourGpus)
{
    // The 4-GPU decomposition is 2x2x1, so atoms near the (x=6, y=6) edge have
    // neighbors owned by the DIAGONAL subdomain. A single forward halo pass
    // would never deliver those corner atoms; only the 3-axis cascade (x-pass
    // then y-pass forwarding x-ghosts) does. This test fails without the
    // cascade and passes with it — owned-atom LJ forces must match single-GPU.
    cuda::md::MultiGpu mg(4);
    ASSERT_EQ(mg.count(), 4);

    auto g = make_grid(12.0);
    const int n = g.nlocal();
    for (int i = 0; i < n; ++i)
    {
        g.span(kAtom_x)[i] += 0.4 * std::sin(0.7 * i + 0.1);
        g.span(kAtom_y)[i] += 0.4 * std::sin(1.3 * i + 0.2);
        g.span(kAtom_z)[i] += 0.4 * std::sin(1.9 * i + 0.3);
    }
    const double cut = 3.5;
    const double eps = 1.0;
    const double sig = 2.5;

    cpu::Frame ref(n);
    for (int i = 0; i < n; ++i)
        ref.span(kAtom_tag)[i] = i;
    {
        cuda::md::MultiGpu mg1(1);
        mg1.partition(g);
        mg1.build_halo(cut);
        mg1.compute_lj_bruteforce(cut, eps, sig);
        mg1.gather_forces(ref);
    }

    mg.partition(g); // creates the SpatialGrid

    // Confirm the decomposition genuinely needs the cascade (>1 axis split).
    const auto dims = mg.domain().dims();
    int split_axes = static_cast<int>(dims[0] > 1) + static_cast<int>(dims[1] > 1) + static_cast<int>(dims[2] > 1);
    ASSERT_GE(split_axes, 2) << "4-GPU layout should split >=2 axes";

    mg.build_halo(cut);
    mg.compute_lj_bruteforce(cut, eps, sig);
    cpu::Frame mf(n);
    for (int i = 0; i < n; ++i)
        mf.span(kAtom_tag)[i] = i;
    mg.gather_forces(mf);

    for (int i = 0; i < n; ++i)
    {
        EXPECT_NEAR(mf.span(kAtom_fx)[i], ref.span(kAtom_fx)[i], 1e-3) << "atom " << i;
        EXPECT_NEAR(mf.span(kAtom_fy)[i], ref.span(kAtom_fy)[i], 1e-3) << "atom " << i;
        EXPECT_NEAR(mf.span(kAtom_fz)[i], ref.span(kAtom_fz)[i], 1e-3) << "atom " << i;
    }
}

TEST(MultiGpu, MigrateReassignsOwnersOnTwoGpus)
{
    // Shift every owned atom +6 in x (box 24, dims {2,1,1}, boundary x=12) so a
    // large fraction crosses into the neighbor subdomain, then migrate(). After
    // migration: (a) owned counts per subdomain match owner_of on the shifted
    // positions, (b) total owned atoms conserved, (c) every atom's full state
    // (shifted position + velocity, resolved by tag) is preserved.
    cuda::md::MultiGpu mg(2);
    ASSERT_EQ(mg.count(), 2);
    auto g = make_grid_n(8, 24.0);
    const int n = g.nlocal();
    for (int i = 0; i < n; ++i)
    {
        g.span(kAtom_vx)[i] = 0.013 * std::sin(0.5 * i);
        g.span(kAtom_vy)[i] = 0.017 * std::sin(0.9 * i);
        g.span(kAtom_vz)[i] = 0.019 * std::sin(1.1 * i);
    }
    // Half of each slab moves: a migration channel reserves 50% of the
    // largest owned count (the default 10% would fault, see below).
    mg.partition(g, 2.0, 0.5);
    ASSERT_EQ(mg.domain().dims(), (std::array<int, 3>{2, 1, 1}));

    const float delta = 6.0f;
    for (int s = 0; s < 2; ++s)
    {
        int nl = mg.n_local(s);
        cudaSetDevice(mg.devices().device_id(s));
        int block = 128;
        int grid = (nl + block - 1) / block;
        shift_owned_x<<<grid, block>>>(mg.frame(s).atoms.x, mg.frame(s).atoms.x_corr, nl, delta);
    }
    for (int s = 0; s < 2; ++s)
    {
        cudaSetDevice(mg.devices().device_id(s));
        cudaDeviceSynchronize();
    }

    mg.migrate();

    // (a) per-subdomain owned counts vs owner_of on the shifted positions.
    const auto& dd = mg.domain();
    std::vector<int> expect(2, 0);
    for (int i = 0; i < n; ++i)
        expect[dd.owner_of(g.span(kAtom_x)[i] + 6.0, g.span(kAtom_y)[i], g.span(kAtom_z)[i])]++;
    int total = 0;
    for (int s = 0; s < 2; ++s)
    {
        EXPECT_EQ(mg.n_local(s), expect[s]) << "slab " << s;
        total += mg.n_local(s);
    }
    EXPECT_EQ(total, n) << "atoms conserved across migration";

    // (c) full state preserved, resolved by tag.
    cpu::Frame out(n);
    for (int i = 0; i < n; ++i)
        out.span(kAtom_tag)[i] = i;
    mg.gather(out);
    for (int i = 0; i < n; ++i)
    {
        EXPECT_NEAR(out.span(kAtom_x)[i], g.span(kAtom_x)[i] + 6.0, 2e-3) << "atom " << i;
        EXPECT_NEAR(out.span(kAtom_y)[i], g.span(kAtom_y)[i], 2e-3) << "atom " << i;
        EXPECT_NEAR(out.span(kAtom_z)[i], g.span(kAtom_z)[i], 2e-3) << "atom " << i;
        EXPECT_NEAR(out.span(kAtom_vx)[i], g.span(kAtom_vx)[i], 1e-4) << "atom " << i;
        EXPECT_NEAR(out.span(kAtom_vz)[i], g.span(kAtom_vz)[i], 1e-4) << "atom " << i;
    }
}

TEST(MultiGpu, MigrationPastChannelReserveRaisesDomainFaultOnTwoGpus)
{
    // The same half-slab move with the default 10% channel reserve (64 rows
    // here, 128 leavers per slab): the device records ForceFault::
    // kDomainReserve instead of reading the counts back, and the next host
    // read of the state reports it.
    cuda::md::MultiGpu mg(2);
    ASSERT_EQ(mg.count(), 2);
    auto g = make_grid_n(8, 24.0);
    const int n = g.nlocal();
    mg.partition(g, 2.0);
    for (int s = 0; s < 2; ++s)
    {
        int nl = mg.n_local(s);
        cudaSetDevice(mg.devices().device_id(s));
        shift_owned_x<<<(nl + 127) / 128, 128>>>(mg.frame(s).atoms.x, mg.frame(s).atoms.x_corr, nl, 6.0f);
    }
    mg.migrate();
    cpu::Frame out(n);
    try
    {
        mg.gather(out);
        FAIL() << "a migration past its reserve must fault";
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_NE(std::string(e.what()).find("migrate_headroom"), std::string::npos) << e.what();
    }
}

namespace
{
// side^3 LJ lattice (spacing 1.2 sigma, box side*1.2) with harmonic bonds
// between x-neighbors of each row, drifting along x (vx = 2 plus a
// deterministic jitter): every reneighbor migrates atoms across the x split,
// a whole x-layer (side^2 atoms) at a time (the md.multi-gpu-nve system).
cpu::Frame make_drifting_chains(int side)
{
    const double spacing = 1.2;
    const int n = side * side * side;
    cpu::Frame f(n);
    f.box.set_cell(Mat3::cubic(side * spacing));
    auto tag_of = [side](int ix, int iy, int iz) { return (ix * side + iy) * side + iz; };
    for (int ix = 0; ix < side; ++ix)
    {
        for (int iy = 0; iy < side; ++iy)
        {
            for (int iz = 0; iz < side; ++iz)
            {
                const int i = tag_of(ix, iy, iz);
                f.span(kAtom_x)[i] = (ix + 0.5) * spacing;
                f.span(kAtom_y)[i] = (iy + 0.5) * spacing;
                f.span(kAtom_z)[i] = (iz + 0.5) * spacing;
                f.span(kAtom_vx)[i] = 2.0 + 0.3 * std::sin(0.7 * i);
                f.span(kAtom_vy)[i] = 0.3 * std::sin(1.3 * i + 0.2);
                f.span(kAtom_vz)[i] = 0.3 * std::sin(1.9 * i + 0.4);
                f.span(kAtom_mass)[i] = 1.0;
                f.span(kAtom_type)[i] = 0;
                f.span(kAtom_tag)[i] = i;
            }
        }
    }
    f.rebuild_tag_index(0, f.nlocal());
    for (int iy = 0; iy < side; ++iy)
    {
        for (int iz = 0; iz < side; ++iz)
        {
            for (int ix = 0; ix < side - 1; ++ix)
                f.add_bond(tag_of(ix, iy, iz), tag_of(ix + 1, iy, iz), 0);
        }
    }
    f.build_special_list();
    return f;
}

// Pair + bond engine of the drifting chains (cutoff 2.5 + skin 0.3).
void setup_drifting_chains(cuda::md::MultiGpu& mg, const cpu::Frame& g, double ghost_headroom, double migrate_headroom)
{
    mg.partition(g, ghost_headroom, migrate_headroom);
    mg.setup_force_engine(2.5, 1.0, 1.0, 0.3);
    mg.setup_bonded({100.0}, {1.2});
    mg.enable_special_bonds();
}
} // namespace

// The cluster tiles hold a pair once, in the row of the lower cluster, and
// the exclusion baking clears it from the lists of that row's atoms. On the
// high slab the ghosts (x < 6) sort into lower clusters than the owned atoms
// they are 1-2/1-3/1-4 partners of, so a ghost row must list its owned
// partners or the excluded pair stays live: an unexcluded LJ pair at r = 3
// (|F| = 0.058) on every high-slab atom. Bonded strengths are zero, so the
// energy and forces are the special-excluded LJ alone, pinned tight to the
// single-GPU run (no ghosts).
TEST(MultiGpu, ComputeForcesExcludesSpecialPartnersOfGhostsOnTwoGpus)
{
    auto g = make_bonded_grid(12.0); // every x-row: one dihedral chain
    const std::vector<double> K{0.0};
    const std::vector<double> r0{2.0};
    const std::vector<double> aK{0.0};
    const std::vector<double> aT{1.9};
    const std::vector<std::array<double, 5>> dC{{0.0, 0.0, 0.0, 0.0, 0.0}};
    auto run = [&](int gpus, cpu::Frame& out) {
        cuda::md::MultiGpu m(gpus);
        m.partition(g);
        m.setup_force_engine(5.0, 0.1, 2.0, 2.0);
        m.setup_bonded(K, r0, aK, aT, dC);
        m.enable_special_bonds();
        m.reneighbor();
        m.compute_forces();
        m.gather_forces(out);
        return m.bonded_energy(); // total PE: excluded LJ only
    };
    cpu::Frame fmulti(g.nlocal());
    cpu::Frame fref(g.nlocal());
    const double emulti = run(2, fmulti);
    const double eref = run(1, fref);
    ASSERT_NE(eref, 0.0);
    EXPECT_NEAR(emulti, eref, 1e-5 * std::abs(eref));
    for (int i = 0; i < g.nlocal(); ++i)
    {
        EXPECT_NEAR(fmulti.span(kAtom_fx)[i], fref.span(kAtom_fx)[i], 2e-3) << "fx atom " << i;
        EXPECT_NEAR(fmulti.span(kAtom_fy)[i], fref.span(kAtom_fy)[i], 2e-3) << "fy atom " << i;
        EXPECT_NEAR(fmulti.span(kAtom_fz)[i], fref.span(kAtom_fz)[i], 2e-3) << "fz atom " << i;
    }
}

// A 16^3 drifting lattice moves a whole x-layer (256 atoms) across a face in
// one reneighbor; a 10% channel reserve (205 rows) drops the excess, and the
// bonds of the dropped atoms then miss their partners. The fault names the
// cause, the reserve, not the missing partners that follow from it.
TEST(MultiGpu, MigrationOverflowInRunReportsTheReserveOnTwoGpus)
{
    const auto g = make_drifting_chains(16);
    cuda::md::MultiGpu mg(2);
    setup_drifting_chains(mg, g, 1.0, 0.1);
    try
    {
        mg.run_nve_pe(100, 0.005, 10);
        FAIL() << "a migration past its reserve must fault";
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_NE(std::string(e.what()).find("migrate_headroom"), std::string::npos) << e.what();
    }
}

// run_nve_pe called repeatedly on one MultiGpu continues the trajectory: four
// 50-step calls end where one 200-step call does (same reneighbor cadence;
// each call's opening reneighbor and force at unchanged positions repeat the
// previous call's last ones). Reserves sized for a layer and a half of
// migrants per channel, plus one: an odd reserve leaves the columns of a
// channel unaligned unless they are padded.
TEST(MultiGpu, RunNvePeContinuesAcrossCallsOnTwoGpus)
{
    const int side = 16;
    const auto g = make_drifting_chains(side);
    const double layer = 2.0 / side; // one x-layer / owned atoms
    auto run = [&](int calls, int steps, cpu::Frame& out) {
        cuda::md::MultiGpu mg(2);
        setup_drifting_chains(mg, g, 7.5 * layer, 1.5 * layer + 0.5 / g.nlocal());
        for (int c = 0; c < calls; ++c)
            mg.run_nve_pe(steps, 0.005, 10);
        EXPECT_EQ(mg.n_local(0) + mg.n_local(1), g.nlocal());
        mg.gather(out);
    };
    cpu::Frame one = g;
    cpu::Frame four = g;
    run(1, 200, one);
    run(4, 50, four);
    const double L = side * 1.2;
    double worst = 0.0;
    double moved = 0.0;
    for (int i = 0; i < g.nlocal(); ++i)
    {
        double d[3] = {four.span(kAtom_x)[i] - one.span(kAtom_x)[i], four.span(kAtom_y)[i] - one.span(kAtom_y)[i],
                       four.span(kAtom_z)[i] - one.span(kAtom_z)[i]};
        for (double& v : d)
            worst = std::max(worst, std::abs(v - L * std::nearbyint(v / L)));
        const double dx = one.span(kAtom_x)[i] - g.span(kAtom_x)[i];
        moved = std::max(moved, std::abs(dx - L * std::nearbyint(dx / L)));
    }
    EXPECT_GT(moved, 1.0) << "the lattice drifted ~2 sigma";
    EXPECT_LT(worst, 1e-4) << "positions of the continued run";
}

TEST(MultiGpu, EnableProfilingRegistersPhaseSitesPerDevice)
{
    cuda::md::MultiGpu mg(1);
    mg.enable_profiling(ProfileLevel::components);
    const Profile& profile = mg.profile();
    ASSERT_GT(profile.size(), 0u);
    bool force = false;
    bool migrate = false;
    for (std::size_t i = 0; i < profile.size(); ++i)
    {
        const std::string path = profile.key(static_cast<SiteId>(i)).path();
        force |= path == "multi_gpu/step/compute_forces@gpu0";
        migrate |= path == "multi_gpu/reneighbor/migrate@gpu0";
    }
    EXPECT_TRUE(force);
    EXPECT_TRUE(migrate);
    EXPECT_EQ(profile.level(), ProfileLevel::components);
    mg.enable_profiling(ProfileLevel::off); // releases the rings
    EXPECT_EQ(mg.profile().level(), ProfileLevel::off);
}

TEST(MultiGpu, PartitionAssignsEachAtomToItsOwnerSlabOnce)
{
    auto g = make_grid(12.0);
    cuda::md::MultiGpu mg;
    mg.partition(g);
    int total = 0;
    for (int s = 0; s < mg.count(); ++s)
        total += mg.n_local(s);
    EXPECT_EQ(total, g.nlocal()); // every atom owned by exactly one GPU
    // Owner count per slab should match SpatialGrid::owner_of.
    const auto& dd = mg.domain();
    std::vector<int> expect(mg.count(), 0);
    for (int i = 0; i < g.nlocal(); ++i)
        expect[dd.owner_of(g.span(kAtom_x)[i], g.span(kAtom_y)[i], g.span(kAtom_z)[i])]++;
    for (int s = 0; s < mg.count(); ++s)
        EXPECT_EQ(mg.n_local(s), expect[s]) << "slab " << s;
}
