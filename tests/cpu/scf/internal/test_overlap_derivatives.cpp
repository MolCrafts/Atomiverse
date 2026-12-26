/// @file tests/cpu/scf/internal/test_overlap_derivatives.cpp
/// @brief Unit tests of `cpu::scf::internal::OverlapDerivatives`
///        (cpu/scf/internal/overlap_derivatives.h): Cartesian/spherical
///        overlap-derivative blocks and shell Pulay contractions against
///        PySCF 2.15.1 / libcint pins (water, cation, borane, CH3Br, CH3I in
///        def2-TZVPPD), geometry reuse, permutations and workspace admission.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <omp.h>
#include <sstream>
#include <vector>

#include <gtest/gtest.h>

#include "../../../../tools/pyscf_oracle/overlap_derivatives_cpu_fixture.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/cart2sph.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/overlap_derivatives.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"

namespace {

using namespace ATV;
using namespace ATV::cpu::scf;

namespace response_fixture = overlap_derivatives_cpu_fixture;
using OverlapResponse = internal::OverlapDerivatives;
struct ResponseThreads {
    const int previous = omp_get_max_threads();
    ResponseThreads() {
        const char* env = std::getenv("OMP_NUM_THREADS");
        const int requested = env ? std::stoi(env) : previous;
        omp_set_num_threads(requested);
        int observed = 0;
#pragma omp parallel
        {
#pragma omp single
            observed = omp_get_num_threads();
        }
        EXPECT_EQ(observed, requested);
        ::testing::Test::RecordProperty("observed_omp_threads", observed);
    }
    ~ResponseThreads() { omp_set_num_threads(previous); }
};

const std::vector<response_fixture::Fixture>& response_fixtures() {
    static const auto records = response_fixture::load();
    return records;
}
void build_response(OverlapResponse& e, const response_fixture::Basis& b,
                    bool sph = true, std::size_t budget = 256ull << 20) {
    e.build(b.atoms.atoms, b.shells.shells, b.shells.atom_of,
            sph ? b.c2s.shape()[1] : b.shells.shells.size(),
            sph ? b.transform() : std::vector<double>{}, budget);
}
std::vector<double> response_values(const double* p, std::size_t n) {
    return {p, p + n};
}
void expect_response(const OverlapResponse& e, const response_fixture::Basis& b,
                     const response_fixture::Result& pin, bool sph = true) {
    const auto cart = response_values(e.cartesian_blocks(), e.cartesian_size());
    const auto pulay = response_values(e.shell_pulay(), 3 * e.block_count());
    const double cart_error = response_fixture::error(cart, pin.cart);
    const double pulay_error = response_fixture::error(pulay, pin.pulay);
    EXPECT_LE(cart_error, 1e-10);
    EXPECT_LE(pulay_error, 3e-6);
    if (sph)
        EXPECT_LE(response_fixture::error(
                      response_values(e.spherical_blocks(), e.spherical_size()),
                      pin.sph),
                  1e-10);
    const auto blocks = blocks_from_shells(b.shells.shells);
    EXPECT_LE(response_fixture::translation(cart, blocks), 1e-10);
    for (int d = 0; d < 3; ++d) {
        double sum = 0;
        for (int a = 0; a < e.block_count(); ++a)
            sum += pulay[3 * a + d];
        EXPECT_LE(std::abs(sum), 1e-10);
    }
    std::size_t co = 0, so = 0;
    for (int a = 0; a < e.block_count(); ++a)
        for (int z = 0; z <= a; ++z) {
            EXPECT_EQ(e.block(a, z), e.cartesian_blocks() + co);
            co += 6 * blocks[a].n_cart * blocks[z].n_cart;
            if (sph) {
                EXPECT_EQ(e.block(a, z, true), e.spherical_blocks() + so);
                so += 6 * (2 * blocks[a].l + 1) * (2 * blocks[z].l + 1);
            }
        }
    EXPECT_EQ(co, e.cartesian_size());
    if (sph)
        EXPECT_EQ(so, e.spherical_size());
    std::ostringstream measured;
    measured << std::scientific << std::setprecision(16) << cart_error;
    ::testing::Test::RecordProperty("cartesian_max_abs_error", measured.str());
    measured.str("");
    measured.clear();
    measured << std::scientific << std::setprecision(16) << pulay_error;
    ::testing::Test::RecordProperty("pulay_max_abs_error", measured.str());
}
void expect_response_pin(int index) {
    const auto& f = response_fixtures()[index];
    SCOPED_TRACE(f.name);
    response_fixture::Basis b(f);
    for (bool sph : {false, true}) {
        OverlapResponse e;
        build_response(e, b, sph);
        EXPECT_EQ(e.block_count(), f.nbas);
        EXPECT_EQ(e.pair_count(), f.nbas * (f.nbas + 1) / 2);
        e.refresh_geometry(f.xyz.data());
        e.compute(sph ? f.w.data() : f.wcart.data());
        expect_response(e, b,
                        {f.cart, sph ? f.sph : std::vector<double>{},
                         sph ? f.pulay_sph : f.pulay_cart},
                        sph);
    }
}
TEST(OverlapDerivatives, ComputeContractedGPair) {
    // PySCF 2.15.1, pin_rhf_high_l.py, shells 4 and 10.
    const double alpha[] = {.9, .4},
                 coeff[] = {.7470751769771943, .03442592325631634};
    std::vector<native::Shell> shells;
    std::vector<int> owners;
    const internal::CartToSph table;
    const auto& g = table.matrix(4);
    std::vector<double> transform(30 * 18);
    for (int a = 0; a < 2; ++a) {
        for (int i = 0; i < 15; ++i) {
            shells.push_back(
                {2, alpha, coeff, {.2 * a, -.6 * a, .8 * a}, 4, i});
            owners.push_back(a);
            for (int j = 0; j < 9; ++j)
                transform[(15 * a + i) * 18 + 9 * a + j] = g(i, j);
        }
    }
    OverlapResponse e;
    e.build({{1, {0, 0, 0}}, {1, {.2, -.6, .8}}}, shells, owners, 18,
            transform);
    const std::vector<double> w(18 * 18);
    e.compute(w.data());
    // Canonical block is transposed, so shell 4 is the second leg.
    EXPECT_NEAR(e.block(1, 0)[3 * 225], .24596404657207116, 1e-11);
    EXPECT_NEAR(e.block(1, 0)[6 * 225 - 1], .7772732178973207, 1e-11);
    EXPECT_NEAR(e.block(1, 0, true)[3 * 81], .35136287043629566, 1e-11);
    EXPECT_NEAR(e.block(1, 0, true)[6 * 81 - 1], .17883590524412343, 1e-11);
}

TEST(OverlapDerivatives, WaterPins) {
    const ResponseThreads threads;
    expect_response_pin(0);
}
TEST(OverlapDerivatives, CationPins) {
    const ResponseThreads threads;
    expect_response_pin(1);
}
TEST(OverlapDerivatives, BoronPins) {
    const ResponseThreads threads;
    expect_response_pin(2);
}
TEST(OverlapDerivatives, BrominePins) {
    const ResponseThreads threads;
    expect_response_pin(3);
}
TEST(OverlapDerivatives, IodinePins) {
    const ResponseThreads threads;
    expect_response_pin(4);
}
TEST(OverlapDerivatives, SignedSharedZeroSpins) {
    const ResponseThreads threads;
    const auto& f = response_fixtures()[1];
    response_fixture::Basis b(f);
    for (bool sph : {false, true}) {
        OverlapResponse e;
        build_response(e, b, sph);
        auto w = sph ? f.w : f.wcart, beta = w;
        const std::vector<double> zero(w.size());
        for (double& x : beta)
            x *= -.4;
        for (int mode = 0; mode < 5; ++mode) {
            const double* second = mode == 0   ? nullptr
                                   : mode == 1 ? beta.data()
                                   : mode == 2 ? w.data()
                                               : zero.data();
            auto total = w;
            for (std::size_t i = 0; i < w.size(); ++i)
                total[i] += second ? second[i] : 0;
            if (mode == 4) {
                w = zero;
                total = zero;
            }
            e.compute(w.data(), second);
            expect_response(
                e, b, response_fixture::cpu_reference(b, total, sph), sph);
            if (mode == 4)
                EXPECT_EQ(response_values(e.shell_pulay(), 3 * f.nbas),
                          std::vector<double>(3 * f.nbas));
        }
    }
}
TEST(OverlapDerivatives, GeometryResetReuse) {
    const ResponseThreads threads;
    const auto& f = response_fixtures()[0];
    response_fixture::Basis b(f);
    OverlapResponse e;
    build_response(e, b);
    const auto* cart = e.cartesian_blocks();
    const auto* sph = e.spherical_blocks();
    const auto* pulay = e.shell_pulay();
    const auto bytes = e.workspace_bytes();
    auto xyz = f.xyz, w = f.w;
    for (int t = 0; t < 3; ++t) {
        for (std::size_t i = 0; i < xyz.size(); ++i)
            xyz[i] += .01 * (i + 1);
        for (double& x : w)
            x *= -.7;
        b.geometry(xyz);
        e.refresh_geometry(xyz.data());
        e.compute(w.data());
        expect_response(e, b, response_fixture::cpu_reference(b, w));
        e.reset();
        EXPECT_EQ(response_values(cart, e.cartesian_size()),
                  std::vector<double>(e.cartesian_size()));
        EXPECT_EQ(response_values(sph, e.spherical_size()),
                  std::vector<double>(e.spherical_size()));
        EXPECT_EQ(response_values(pulay, 3 * f.nbas),
                  std::vector<double>(3 * f.nbas));
        e.compute(w.data());
        expect_response(e, b, response_fixture::cpu_reference(b, w));
        EXPECT_EQ(cart, e.cartesian_blocks());
        EXPECT_EQ(sph, e.spherical_blocks());
        EXPECT_EQ(pulay, e.shell_pulay());
        EXPECT_EQ(bytes, e.workspace_bytes());
    }
    b.geometry(f.xyz);
    e.refresh_geometry(f.xyz.data());
    e.compute(f.w.data());
    expect_response(e, b, {f.cart, f.sph, f.pulay_sph});
}
TEST(OverlapDerivatives, CoincidentShellPermutation) {
    const ResponseThreads threads;
    const auto& f = response_fixtures()[0];
    response_fixture::Basis b(f);
    auto xyz = f.xyz;
    std::copy_n(xyz.begin(), 3, xyz.begin() + 3);
    b.geometry(xyz);
    const auto blocks = blocks_from_shells(b.shells.shells);
    const int n = f.ncart;
    std::vector<double> w(n * n);
    for (int i = 0; i < n * n; ++i)
        w[i] = .005 * std::sin(.3 * i + .2);
    const auto ref = response_fixture::cpu_reference(b, w, false);
    ASSERT_GT(*std::max_element(ref.pulay.begin(), ref.pulay.end()), 1e-6);
    OverlapResponse e;
    build_response(e, b, false);
    e.compute(w.data());
    expect_response(e, b, ref, false);
    b.atoms.atoms[0].Z = 0; // Overlap does not depend on nuclear charge.
    OverlapResponse ghost;
    build_response(ghost, b, false);
    ghost.compute(w.data());
    EXPECT_EQ(response_values(ghost.cartesian_blocks(), ghost.cartesian_size()),
              response_values(e.cartesian_blocks(), e.cartesian_size()));
    std::vector<int> perm, sperm, loc{0};
    for (const auto& block : blocks)
        loc.push_back(loc.back() + 2 * block.l + 1);
    for (int a = f.nbas - 1; a >= 0; --a) {
        for (int i = 0; i < blocks[a].n_cart; ++i)
            perm.push_back(blocks[a].ao_start + i);
        for (int i = loc[a]; i < loc[a + 1]; ++i)
            sperm.push_back(i);
    }
    auto aos = b.shells.shells;
    auto owners = b.shells.atom_of;
    for (int i = 0; i < n; ++i) {
        aos[i] = b.shells.shells[perm[i]];
        owners[i] = b.shells.atom_of[perm[i]];
    }
    for (bool spherical : {false, true}) {
        const auto& order = spherical ? sperm : perm;
        const auto& source = spherical ? f.w : w;
        const int ns = order.size();
        std::vector<double> wp(ns * ns), cp(spherical ? n * ns : 0);
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j)
                wp[i * ns + j] = source[order[i] * ns + order[j]];
        if (spherical)
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < ns; ++j)
                    cp[i * ns + j] = b.c2s(perm[i], sperm[j]);
        const auto original =
            response_fixture::cpu_reference(b, source, spherical);
        OverlapResponse reversed;
        reversed.build(b.atoms.atoms, aos, owners, ns, cp);
        reversed.compute(wp.data());
        for (int a = 0; a < f.nbas; ++a)
            for (int d = 0; d < 3; ++d)
                EXPECT_NEAR(reversed.shell_pulay()[3 * a + d],
                            original.pulay[3 * (f.nbas - 1 - a) + d], 3e-6);
        std::vector<std::size_t> offsets{0};
        for (int hi = 0; hi < f.nbas; ++hi)
            for (int lo = 0; lo <= hi; ++lo)
                offsets.push_back(
                    offsets.back()
                    + 6
                          * (spherical
                                 ? (2 * blocks[hi].l + 1)
                                       * (2 * blocks[lo].l + 1)
                                 : blocks[hi].n_cart * blocks[lo].n_cart));
        // Reversal exchanges canonical bra/ket: compare every component and leg.
        for (int a = 0; a < f.nbas; ++a)
            for (int z = 0; z <= a; ++z) {
                const int oa = f.nbas - 1 - a, ob = f.nbas - 1 - z;
                const int na =
                    spherical ? 2 * blocks[oa].l + 1 : blocks[oa].n_cart;
                const int nz =
                    spherical ? 2 * blocks[ob].l + 1 : blocks[ob].n_cart;
                const auto* got = reversed.block(a, z, spherical);
                // original canonical block (ob,oa), independent center leg swapped.
                const auto offset = offsets[ob * (ob + 1) / 2 + oa];
                const auto& values = spherical ? original.sph : original.cart;
                for (int leg = 0; leg < 2; ++leg)
                    for (int d = 0; d < 3; ++d)
                        for (int i = 0; i < na; ++i)
                            for (int j = 0; j < nz; ++j) {
                                // Same-shell ordering does not exchange center labels.
                                const int old_leg = a == z ? leg : 1 - leg;
                                const int old_i = a == z ? i : j,
                                          old_j = a == z ? j : i;
                                const int stride = a == z ? nz : na;
                                EXPECT_NEAR(
                                    got[(3 * leg + d) * na * nz + i * nz + j],
                                    values[offset + (3 * old_leg + d) * na * nz
                                           + old_i * stride + old_j],
                                    1e-10);
                            }
            }
    }
}
TEST(OverlapDerivatives, TightDiffusePrimitivePairs) {
    const ResponseThreads threads;
    // Unsorted, signed contractions, all s/p/d/f classes, both independent
    // centers, including primitive-pair counts above 64 and diffuse tails.
    std::vector<double> alpha{.002, 300., .001, 2., .03, 15., .5, .006, 50.};
    std::vector<native::Atom> atoms{{1, {0, 0, 0}}, {1, {.3, -.2, .4}}};
    std::vector<std::vector<double>> coefficients;
    std::vector<native::Shell> shells;
    std::vector<int> owners;
    coefficients.reserve(8);
    for (int owner = 0; owner < 2; ++owner)
        for (int l = 0; l <= 3; ++l) {
            std::vector<double> c;
            for (std::size_t i = 0; i < alpha.size(); ++i)
                c.push_back((i % 2 ? -.03 : .05)
                            * native::gto_norm(l, alpha[i]));
            coefficients.push_back(std::move(c));
            for (int k = 0; k < n_cart_of(l); ++k)
                shells.push_back({int(alpha.size()),
                                  alpha.data(),
                                  coefficients.back().data(),
                                  {atoms[owner].pos[0], atoms[owner].pos[1],
                                   atoms[owner].pos[2]},
                                  l,
                                  k}),
                    owners.push_back(owner);
        }
    const int n = shells.size();
    std::vector<double> w(n * n);
    for (int i = 0; i < n * n; ++i)
        w[i] = .001 * std::cos(.17 * i);
    const auto blocks = blocks_from_shells(shells);
    for (double distance : {.3, 30., 400.}) {
        SCOPED_TRACE(distance);
        atoms[1].pos[0] = distance;
        for (std::size_t i = 0; i < shells.size(); ++i)
            shells[i].center[0] = atoms[owners[i]].pos[0];
        OverlapResponse e;
        e.build(atoms, shells, owners, n, {});
        e.compute(w.data());
        const auto current = blocks_from_shells(shells);
        std::vector<double> pulay(3 * blocks.size());
        for (int a = 0; a < int(blocks.size()); ++a)
            for (int b = 0; b <= a; ++b) {
                const auto& A = current[a];
                const auto& B = current[b];
                int ac[kMaxNCart][3], bc[kMaxNCart][3];
                fill_cart_comps(A.l, ac);
                fill_cart_comps(B.l, bc);
                const int count = A.n_cart * B.n_cart;
                std::vector<double> ref(6 * count);
                for (int i = 0; i < A.n_cart; ++i)
                    for (int j = 0; j < B.n_cart; ++j)
                        for (int p = 0; p < A.n_prim; ++p)
                            for (int q = 0; q < B.n_prim; ++q)
                                for (int leg = 0; leg < 2; ++leg)
                                    for (int d = 0; d < 3; ++d) {
                                        int x[3] = {ac[i][0], ac[i][1],
                                                    ac[i][2]},
                                            y[3] = {bc[j][0], bc[j][1],
                                                    bc[j][2]};
                                        int* shifted = leg ? y : x;
                                        const int l = shifted[d]++;
                                        double value =
                                            2 * (leg ? B.alpha[q] : A.alpha[p])
                                            * native::overlap_prim_3d(
                                                x, y, A.alpha[p], A.center,
                                                B.alpha[q], B.center);
                                        if (l) {
                                            shifted[d] -= 2;
                                            value -=
                                                l
                                                * native::overlap_prim_3d(
                                                    x, y, A.alpha[p], A.center,
                                                    B.alpha[q], B.center);
                                        }
                                        ref[(3 * leg + d) * count + i * B.n_cart
                                            + j] +=
                                            A.coeff[p] * B.coeff[q] * value;
                                    }
                EXPECT_LE(response_fixture::error(
                              response_values(e.block(a, b), 6 * count), ref),
                          1e-10)
                    << "shells " << a << ',' << b;
                for (int i = 0; i < A.n_cart; ++i)
                    for (int j = 0; j < B.n_cart; ++j) {
                        const double weight =
                            w[(A.ao_start + i) * n + B.ao_start + j]
                            + (a == b
                                   ? 0
                                   : w[(B.ao_start + j) * n + A.ao_start + i]);
                        for (int d = 0; d < 3; ++d) {
                            pulay[3 * a + d] -=
                                weight * ref[d * count + i * B.n_cart + j];
                            pulay[3 * b + d] -=
                                weight
                                * ref[(3 + d) * count + i * B.n_cart + j];
                        }
                    }
            }
        EXPECT_LE(response_fixture::error(
                      response_values(e.shell_pulay(), pulay.size()), pulay),
                  3e-6);
        EXPECT_LE(response_fixture::translation(
                      response_values(e.cartesian_blocks(), e.cartesian_size()),
                      current),
                  1e-10);
    }
}
TEST(OverlapDerivatives, StoredTransforms) {
    const ResponseThreads threads;
    const auto& f = response_fixtures()[0];
    response_fixture::Basis b(f);
    const auto blocks = blocks_from_shells(b.shells.shells);
    int offset = 0;
    for (const auto& block : blocks) {
        const int ns = 2 * block.l + 1;
        for (int i = 0; i < block.n_cart; ++i) {
            // Rotate two spherical functions and rescale a Cartesian row.
            if (ns > 1) {
                const double x = b.c2s(block.ao_start + i, offset);
                const double y = b.c2s(block.ao_start + i, offset + 1);
                b.c2s(block.ao_start + i, offset) = .8 * x - .6 * y;
                b.c2s(block.ao_start + i, offset + 1) = .6 * x + .8 * y;
            }
            for (int j = 0; j < ns; ++j)
                b.c2s(block.ao_start + i, offset + j) *= .7 + .1 * i;
        }
        offset += ns;
    }
    OverlapResponse e;
    build_response(e, b);
    e.compute(f.w.data());
    expect_response(e, b, response_fixture::cpu_reference(b, f.w));
}
TEST(OverlapDerivatives, WorkspaceAdmission) {
    const ResponseThreads threads;
    OverlapResponse empty;
    EXPECT_THROW(empty.compute(nullptr), std::logic_error);
    EXPECT_THROW(empty.refresh_geometry(nullptr), std::logic_error);
    EXPECT_THROW(empty.reset(), std::logic_error);
    EXPECT_THROW(empty.block(0, 0), std::logic_error);
    EXPECT_EQ(empty.workspace_bytes(), 0u);
    empty.build({}, {}, {}, 0, {});
    empty.compute(nullptr);
    empty.refresh_geometry(nullptr);
    empty.reset();
    EXPECT_EQ(empty.pair_count(), 0);
    const auto& f = response_fixtures()[0];
    response_fixture::Basis b(f);
    OverlapResponse e;
    build_response(e, b);
    e.compute(f.w.data());
    const auto bytes = e.workspace_bytes();
    const auto* ptr = e.cartesian_blocks();
    const auto prior = response_values(e.shell_pulay(), 3 * f.nbas);
    EXPECT_THROW(build_response(e, b, true, bytes - 1), std::length_error);
    EXPECT_EQ(bytes, e.workspace_bytes());
    EXPECT_EQ(ptr, e.cartesian_blocks());
    OverlapResponse exact;
    build_response(exact, b, true, bytes);
    exact.compute(f.w.data());
    EXPECT_EQ(response_values(exact.shell_pulay(), 3 * f.nbas), prior);
    auto bad = b.shells.shells;
    bad[0].l = 5;
    EXPECT_THROW(e.build(b.atoms.atoms, bad, b.shells.atom_of, f.ncart, {}),
                 std::invalid_argument);
    auto owner = b.shells.atom_of;
    owner[0] = -1;
    EXPECT_THROW(e.build(b.atoms.atoms, b.shells.shells, owner, f.ncart, {}),
                 std::invalid_argument);
    owner = b.shells.atom_of;
    owner.pop_back();
    EXPECT_THROW(e.build(b.atoms.atoms, b.shells.shells, owner, f.ncart, {}),
                 std::invalid_argument);
    auto transform = b.transform();
    transform[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(e.build(b.atoms.atoms, b.shells.shells, b.shells.atom_of,
                         f.nsph, transform),
                 std::invalid_argument);
    transform = b.transform();
    transform[f.nsph - 1] = .1;
    EXPECT_THROW(e.build(b.atoms.atoms, b.shells.shells, b.shells.atom_of,
                         f.nsph, transform),
                 std::invalid_argument);
    bad = b.shells.shells;
    bad[0].center[0] += 1;
    EXPECT_THROW(e.build(b.atoms.atoms, bad, b.shells.atom_of, f.ncart, {}),
                 std::invalid_argument);
    std::vector<native::Shell> large(8192, b.shells.shells.front());
    std::vector<int> large_owners(large.size(), 0);
    EXPECT_THROW(
        e.build(b.atoms.atoms, large, large_owners, large.size(), {}, bytes),
        std::length_error);
    EXPECT_THROW(e.compute(nullptr), std::invalid_argument);
    EXPECT_THROW(e.refresh_geometry(nullptr), std::invalid_argument);
    EXPECT_THROW(e.block(-1, 0), std::out_of_range);
    EXPECT_THROW(e.block(0, 1), std::out_of_range);
    EXPECT_EQ(response_values(e.shell_pulay(), 3 * f.nbas), prior);
    e.compute(f.w.data());
    expect_response(e, b, {f.cart, f.sph, f.pulay_sph});
}
} // namespace
