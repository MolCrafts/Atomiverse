#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/pb_sphere.h"
#include <gtest/gtest.h>
#include <limits>

using namespace ATV;
using cpu::PbSphere;

TEST(PbSphere, ConstructorRejectsInvalidParameters) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(PbSphere({nan, 0, 0}, 1, 1, 1, 0, 1), std::invalid_argument);
    EXPECT_THROW(PbSphere({}, 0, 1, 1, 0, 1), std::invalid_argument);
    EXPECT_THROW(PbSphere({}, 1, -1, 1, 0, 1), std::invalid_argument);
    EXPECT_THROW(PbSphere({}, 1, 1, nan, 0, 1), std::invalid_argument);
    EXPECT_THROW(PbSphere({}, 1, 1, 1, -1, 1), std::invalid_argument);
    EXPECT_THROW(PbSphere({}, 1, 1, 1, 0, -1), std::invalid_argument);
}

TEST(PbSphere, BuildRejectsDoubleScreeningAndOversizedWorkspace) {
    cpu::Context ctx;
    cpu::Frame f(1);
    PbSphere pb({}, 1, 1, 2, 0, 0);
    ctx.units.dielectric = 2;
    EXPECT_THROW(pb.build({ctx, f}), std::invalid_argument);
    ctx.units.dielectric = 1;
    PbSphere huge({}, 1, 1, 2, 0, std::numeric_limits<int>::max());
    EXPECT_THROW(huge.build({ctx, f}), std::length_error);
}

TEST(PbSphere, LaunchAddsDipoleResponseAtCenterAndAxis) {
    cpu::Context ctx;
    ctx.units = units::from_style("metal");
    cpu::Frame f(2);
    f.span(kAtom_charge)[0] = 1;
    f.span(kAtom_charge)[1] = -2;
    f.span(kAtom_z)[1] = 1;
    f.span(kAtom_fz)[0] = 3;
    f.meta.get(kEnergy) = 5;
    PbSphere pb({}, 2, 1, 2, 0, 1);
    pb.build({ctx, f});
    pb.launch({ctx, f, 0, 0});
    // b0 = -1/2, b1 = -2/5, monopole and axial dipole both -1.
    const double k = ctx.units.coulomb_constant();
    EXPECT_NEAR(f.meta.get(kEnergy), 5 - 0.9 * k / 4, 1e-12);
    EXPECT_NEAR(f.meta.get(kEnergyPair), -0.9 * k / 4, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fz)[0], 3 - k / 10, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fz)[1], k / 5, 1e-12);
    EXPECT_NEAR(f.meta.get(kStress)[2], k / 5, 1e-12);
}

TEST(PbSphere, LaunchRejectsInvalidRowsBeforePublication) {
    cpu::Context ctx;
    cpu::Frame f(2);
    PbSphere pb({}, 1, 1, 2, 1, 3);
    pb.build({ctx, f});
    f.span(kAtom_charge)[0] = 1;
    f.span(kAtom_x)[0] = 0.5;
    for (double x : {1., 2., std::numeric_limits<double>::quiet_NaN()}) {
        f.span(kAtom_x)[1] = x;
        EXPECT_THROW(pb.launch({ctx, f, 0, 0}), std::invalid_argument);
    }
    f.span(kAtom_x)[1] = 0;
    f.span(kAtom_charge)[1] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(pb.launch({ctx, f, 0, 0}), std::invalid_argument);

    // 4² + 4² + 7² = 9², but the normalized norm can round below one.
    PbSphere sphere({}, 9, 1, 2, 1, 3);
    sphere.build({ctx, f});
    f.span(kAtom_charge)[1] = 1;
    f.span(kAtom_x)[1] = 4;
    f.span(kAtom_y)[1] = 4;
    f.span(kAtom_z)[1] = 7;
    EXPECT_THROW(sphere.launch({ctx, f, 0, 0}), std::invalid_argument);
    EXPECT_EQ(f.meta.get(kEnergy), 0);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
}

TEST(PbSphere, LaunchReducesScreenedMomentsAndHonorsOutputRequests) {
    cpu::Context ctx;
    ctx.units = units::from_style("metal");
    cpu::md::ChunkForces arena;
    ctx.md.chunk_forces = &arena;
    cpu::Frame f(64);
    for (int i = 0; i < 64; ++i) {
        f.span(kAtom_charge)[i] = 1. / 64;
        f.span(kAtom_x)[i] = 1;
    }
    // Coincident rows are one unit charge. At x=kappa*a=1, b0=-1/2,
    // t1=1/2, b1=-1/7 even though both dielectrics are one.
    PbSphere pb({}, 2, 1, 1, 0.5, 1);
    pb.build({ctx, f});
    const double k = ctx.units.coulomb_constant();
    for (bool derivatives : {false, true}) {
        f.meta.get(kEnergy) = 0;
        pb.launch({ctx, f, 0, 0, derivatives, derivatives});
        arena.flush();
        EXPECT_NEAR(f.meta.get(kEnergy), -k * (0.5 + 0.25 / 7) / 4, 1e-12);
        EXPECT_NEAR(f.meta.get(kStress)[0], derivatives ? k / 56 : 0, 1e-12);
        for (int i = 0; i < f.nlocal(); ++i)
            EXPECT_NEAR(f.span(kAtom_fx)[i], derivatives ? k / (56 * 64) : 0,
                        1e-12);
    }
}
