/// @file tests/cpu/scf/stages/test_density_stage.cpp
/// @brief Unit tests of `cpu::scf::DensityStage`
///        (cpu/scf/stages/density_stage.h): density build + damping and the
///        four energy branches (restricted / unrestricted × HF / KS at the Fock
///        density), bit-identical to `internal::DensityBuilder` and the
///        solver's energy contraction.

#ifdef ATV_HAS_HF

#include <cmath>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/frame/frame.h"

#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/grid.h"
#include "atomiverse/cpu/xc/xc_functional.h"

#include "atomiverse/cpu/scf/internal/density_builder.h"
#include "atomiverse/cpu/scf/internal/scf_types.h"

#include "atomiverse/cpu/scf/stages/density_stage.h"

#include "cpu/driver/driver_test_helpers.h"
#include "cpu/scf/stages/scf_stage_test_helpers.h"

using namespace ATV;
using atv_test::scf::at_stage;
using atv_test::scf::MatBitEqual;
using atv_test::scf::sample_S;
using atv_test::scf::sample_X;
using atv_test::scf::ScalarBitEqual;
using atv_test::scf::sym2;
using atv_test::scf::VecBitEqual;
using cpu::scf::RealMatrix;
using cpu::scf::RealVector;
using cpu::scf::internal::DensityBuilder;

// Structural contract of the stage under test.
static_assert(std::is_base_of_v<cpu::Component, cpu::scf::DensityStage>,
              "DensityStage is a Component");

namespace {

/// @brief Element-wise sum of A ∘ B — the scf_solver.cpp energy contraction.
double frob_dot(const RealMatrix& a, const RealMatrix& b) {
    return xt::sum(a * b)();
}

/// @brief Drive one DensityStage launch and return the branch's own energies.
struct DensityRun {
    RealMatrix Pa_out, Pb_out;
    double e_total, e_one, e_coulomb;
};

DensityRun run_density(bool restricted, bool is_hf, double damping,
                       bool diis_active, const RealMatrix& Ca,
                       const RealMatrix& Cb, const RealMatrix& Fa,
                       const RealMatrix& Fb, const RealMatrix& Hcore,
                       const RealMatrix& J, int n_alpha, int n_beta,
                       int n_basis, double e_xc_grid, double e_exact_exchange,
                       double v_nuc, const RealMatrix& Pa_old,
                       const RealMatrix& Pb_old) {
    DensityRun r;
    r.Pa_out = Pa_old; // in/out: old density in, new density out
    r.Pb_out = Pb_old;
    r.e_total = r.e_one = r.e_coulomb = 0.0;

    bool diis_flag = diis_active;
    int na = n_alpha, nb = n_beta, nbf = n_basis;
    double exc = e_xc_grid, exx = e_exact_exchange, vnuc = v_nuc;

    cpu::scf::DensityStage dens(restricted, is_hf, damping, Ca, Cb, Fa, Fb,
                                Hcore, J, na, nb, nbf, diis_flag, exc, exx,
                                vnuc, r.Pa_out, r.Pb_out, r.e_total, r.e_one,
                                r.e_coulomb);
    cpu::Context rt;
    cpu::Frame fr = atv_test::make_trivial_frame();
    cpu::BuildContext bc{rt, fr};
    dens.build(bc);
    auto lc = at_stage(rt, fr, scf::Phase::density);
    dens.launch(lc);
    return r;
}

} // namespace

TEST(DensityStage, LaunchUsesOldDensityEnergyAndDampingForRestrictedHf) {
    RealMatrix C = sym2(0.8, 0.6, -0.8); // occupied col = (0.8, 0.6)
    RealMatrix Hcore = sym2(-1.2, 0.1, -0.9);
    RealMatrix F = sym2(-1.0, 0.4, -0.6);
    RealMatrix J = xt::zeros<double>({2, 2});
    RealMatrix P_old = sym2(1.0, 0.25, 0.7);
    const double damping = 0.4, v_nuc = 0.7;

    DensityRun got =
        run_density(/*restricted=*/true, /*is_hf=*/true, damping,
                    /*diis_active=*/false, C, C, F, F, Hcore, J,
                    /*n_alpha=*/1, /*n_beta=*/1, /*n_basis=*/2,
                    /*e_xc=*/0.0, /*e_exact=*/0.0, v_nuc, P_old, P_old);

    DensityBuilder db;
    RealMatrix P_new = db.step(C, 1, 2, 2.0);
    RealMatrix P_next = (1.0 - damping) * P_new + damping * P_old; // DIIS off
    double e_total = 0.5 * frob_dot(Hcore + F, P_old) + v_nuc;     // OLD P
    double e_one = frob_dot(Hcore, P_old);

    EXPECT_TRUE(MatBitEqual(got.Pa_out, P_next));
    EXPECT_TRUE(MatBitEqual(got.Pb_out, P_next)) << "restricted β mirrors α";
    EXPECT_TRUE(ScalarBitEqual(got.e_total, e_total));
    EXPECT_TRUE(ScalarBitEqual(got.e_one, e_one));
    EXPECT_TRUE(ScalarBitEqual(got.e_coulomb, 0.0));
}

TEST(DensityStage, LaunchSkipsDampingWhileDiisActive) {
    RealMatrix C = sym2(0.8, 0.6, -0.8);
    RealMatrix Hcore = sym2(-1.2, 0.1, -0.9);
    RealMatrix F = sym2(-1.0, 0.4, -0.6);
    RealMatrix J = xt::zeros<double>({2, 2});
    RealMatrix P_old = sym2(1.0, 0.25, 0.7);

    DensityRun got = run_density(true, true, /*damping=*/0.4,
                                 /*diis_active=*/true, C, C, F, F, Hcore, J, 1,
                                 1, 2, 0.0, 0.0, 0.7, P_old, P_old);

    DensityBuilder db;
    RealMatrix P_new = db.step(C, 1, 2, 2.0); // damping suppressed when DIIS on
    EXPECT_TRUE(MatBitEqual(got.Pa_out, P_new));
}

TEST(DensityStage, LaunchUsesFockDensityEnergyForRestrictedKs) {
    RealMatrix C = sym2(0.8, 0.6, -0.8);
    RealMatrix Hcore = sym2(-1.2, 0.1, -0.9);
    RealMatrix F = sym2(-1.0, 0.4, -0.6); // unused by KS energy
    RealMatrix J = sym2(0.9, 0.2, 0.7);
    RealMatrix P_old = sym2(1.0, 0.25, 0.7);
    const double e_xc = -0.55, e_exact = 0.0, v_nuc = 0.7;

    DensityRun got =
        run_density(/*restricted=*/true, /*is_hf=*/false,
                    /*damping=*/0.0, /*diis_active=*/false, C, C, F, F, Hcore,
                    J, 1, 1, 2, e_xc, e_exact, v_nuc, P_old, P_old);

    DensityBuilder db;
    RealMatrix P_new = db.step(C, 1, 2, 2.0);
    // Independent traces, with both off-diagonal entries counted.
    const double e_one = -1.2L + 2 * 0.1L * 0.25L - 0.9L * 0.7L;
    const double e_coulomb = 0.5L * (0.9L + 2 * 0.2L * 0.25L + 0.7L * 0.7L);
    const double e_total = e_one + e_coulomb + e_exact + e_xc + v_nuc;

    EXPECT_TRUE(MatBitEqual(got.Pa_out, P_new));
    EXPECT_TRUE(ScalarBitEqual(got.e_one, e_one));
    EXPECT_TRUE(ScalarBitEqual(got.e_coulomb, e_coulomb));
    EXPECT_TRUE(ScalarBitEqual(got.e_total, e_total));
}

TEST(DensityStage, LaunchUsesOldDensityEnergyForUnrestrictedHf) {
    RealMatrix Ca = sym2(0.8, 0.6, -0.8);
    RealMatrix Cb = sym2(0.6, 0.8, -0.6);
    RealMatrix Hcore = sym2(-1.2, 0.1, -0.9);
    RealMatrix Fa = sym2(-1.0, 0.4, -0.6);
    RealMatrix Fb = sym2(-0.9, 0.3, -0.5);
    RealMatrix J = xt::zeros<double>({2, 2});
    RealMatrix Pa_old = sym2(1.0, 0.25, 0.7);
    RealMatrix Pb_old = sym2(0.6, 0.15, 0.4);
    const double v_nuc = 0.7;

    DensityRun got =
        run_density(/*restricted=*/false, /*is_hf=*/true, /*damping=*/0.0,
                    /*diis_active=*/false, Ca, Cb, Fa, Fb, Hcore, J, 1, 1, 2,
                    0.0, 0.0, v_nuc, Pa_old, Pb_old);

    DensityBuilder db;
    RealMatrix Pa_new = db.step(Ca, 1, 2);
    RealMatrix Pb_new = db.step(Cb, 1, 2);
    double e_total = 0.5
                         * (frob_dot(Hcore + Fa, Pa_old) // OLD densities
                            + frob_dot(Hcore + Fb, Pb_old))
                     + v_nuc;
    double e_one = frob_dot(Hcore, Pa_old) + frob_dot(Hcore, Pb_old);

    EXPECT_TRUE(MatBitEqual(got.Pa_out, Pa_new));
    EXPECT_TRUE(MatBitEqual(got.Pb_out, Pb_new));
    EXPECT_TRUE(ScalarBitEqual(got.e_total, e_total));
    EXPECT_TRUE(ScalarBitEqual(got.e_one, e_one));
}

TEST(DensityStage, LaunchUsesFockDensityEnergyForUnrestrictedKs) {
    RealMatrix Ca = sym2(0.8, 0.6, -0.8);
    RealMatrix Cb = sym2(0.6, 0.8, -0.6);
    RealMatrix Hcore = sym2(-1.2, 0.1, -0.9);
    RealMatrix Fa = sym2(-1.0, 0.4, -0.6); // unused by KS energy
    RealMatrix Fb = sym2(-0.9, 0.3, -0.5);
    RealMatrix J = sym2(0.9, 0.2, 0.7);
    RealMatrix Pa_old = sym2(1.0, 0.25, 0.7);
    RealMatrix Pb_old = sym2(0.6, 0.15, 0.4);
    const double e_xc = -0.6, e_exact = 0.05, v_nuc = 0.7;

    DensityRun got =
        run_density(/*restricted=*/false, /*is_hf=*/false, /*damping=*/0.0,
                    /*diis_active=*/false, Ca, Cb, Fa, Fb, Hcore, J, 1, 1, 2,
                    e_xc, e_exact, v_nuc, Pa_old, Pb_old);

    DensityBuilder db;
    RealMatrix Pa_new = db.step(Ca, 1, 2);
    RealMatrix Pb_new = db.step(Cb, 1, 2);
    RealMatrix P_total = Pa_old + Pb_old;
    double e_one = xt::sum<long double>(Hcore * P_total)();
    double e_coulomb = 0.5L * xt::sum<long double>(J * P_total)();
    double e_total = e_one + e_coulomb + e_exact + e_xc + v_nuc;

    EXPECT_TRUE(MatBitEqual(got.Pa_out, Pa_new));
    EXPECT_TRUE(MatBitEqual(got.Pb_out, Pb_new));
    EXPECT_TRUE(ScalarBitEqual(got.e_one, e_one));
    EXPECT_TRUE(ScalarBitEqual(got.e_coulomb, e_coulomb));
    EXPECT_TRUE(ScalarBitEqual(got.e_total, e_total));
}

TEST(DensityStage, LaunchTracksOnlyLiveReferenceAcrossTwoRotations) {
    using cpu::scf::MomStyle;
    // S^(1/2) C rotates by ~37 then ~74 degrees. Only live MOM follows
    // column zero through the second rotation. Beta has no electrons.
    const RealMatrix S = sym2(4, 0, 1), zero = sym2(0, 0, 0);
    const int na = 1, nb = 0, n = 2;
    const bool diis = true;
    const double z = 0;
    for (auto style : {MomStyle::MOM, MomStyle::IMOM}) {
        RealMatrix C = {{0.4, -0.3}, {0.6, 0.8}};
        RealMatrix ref = {{0.5}, {0.0}}, empty;
        RealMatrix Pa = zero, Pb = zero;
        double total, one, coulomb;
        cpu::scf::DensityStage stage(
            false, true, z, C, C, zero, zero, zero, zero, na, nb, n, diis, z, z,
            z, Pa, Pb, total, one, coulomb, false, z, z, S, style, ref, empty);
        cpu::Context rt;
        cpu::Frame frame = atv_test::make_trivial_frame();
        stage.build(cpu::BuildContext{rt, frame});
        auto ctx = at_stage(rt, frame, scf::Phase::density);
        stage.launch(ctx);
        EXPECT_NEAR(Pa(0, 1), 0.24, 1e-14);
        C = {{0.14, -0.48}, {0.96, 0.28}};
        stage.launch(ctx);
        EXPECT_NEAR(Pa(0, 1), style == MomStyle::MOM ? 0.1344 : -0.1344, 1e-14);
        EXPECT_TRUE(MatBitEqual(Pb, zero));
    }
}

#endif // ATV_HAS_HF
