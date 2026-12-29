#include "atomiverse/cpu/planewave/internal/density_builder.h"
#include "atomiverse/cpu/planewave/internal/paw_augmentation.h"
#include "atomiverse/cpu/planewave/internal/upf_reader.h"
#include "atomiverse/cpu/planewave/pw.h"
#include "support/data_path.h"
#include <gtest/gtest.h>
using namespace ATV::cpu::pw::internal;

TEST(PawAugmentation, ConstructorRecoversIntegratedOverlapAtZeroMomentum)
{
    // QE 7.6 ld1.x, embedded input of He.paw.UPF. PP_Q is the integrated
    // charge difference for each pair of s partial waves.
    PWSetup setup;
    setup.ions.species.push_back(
        std::make_shared<NcPotentialData>(read_paw_upf(atv_test::data_path("pw/He.paw.UPF").string())));
    setup.ions.positions.emplace_back(0, 0, 0);
    setup.ions.atom_species = {0};
    setup.gv0.g.emplace_back(0, 0, 0);
    ATV::cpu::pw::PWResult result;
    PawAugmentation aug(setup, result, true);
    const auto& q = aug.blocks()[0].q;
    EXPECT_NEAR(q[0], 0.1181215972977073, 1e-8);
    EXPECT_NEAR(q[1], 0.08444404059765369, 1e-8);
    EXPECT_NEAR(q[3], 0.060343404040968225, 1e-8);
    EXPECT_EQ(result.paw_density[0], (std::vector<double>{2., 0., 0.}));
}

TEST(PawAugmentation, FinishMixesFourierModesWithoutGrowingCompactWorkspace)
{
    // With no on-site terms and zero output density, the residual is the
    // input norm and the first mix scales each mode by 1 - beta.
    PWSetup setup;
    setup.gv0.g = {{0, 0, 0}, {1, 0, 0}, {-1, 0, 0}};
    setup.gv0.h = {0, 1, -1};
    setup.gv0.k = setup.gv0.l = {0, 0, 0};
    ATV::cpu::pw::PWResult result;
    PawAugmentation aug(setup, result, true);
    PWWorkspace ws;
    ws.gvec = &setup.gv0;
    ws.n_g = setup.gv0.count();
    ws.fft_nx = ws.fft_ny = ws.fft_nz = 4;
    ws.fft = std::make_unique<FFTPlan3D>(4, 4, 4);
    ws.nr = ws.fft->nr();
    ws.nc = ws.fft->nc();
    ws.rho_G = decltype(ws.rho_G){4., 1., 1.};
    ws.mix_beta = .25;
    const auto old_size = ws.rho_G_old.size();
    DensityBuilder density;
    density.prepare(ws);
    density.begin(ws);
    double energy = 0;
    EXPECT_NEAR(aug.finish(ws, density, energy), std::sqrt(18.), 1e-14);
    EXPECT_EQ(ws.rho_G_old.size(), old_size);
    EXPECT_EQ(ws.rho_G[0], 3.);
    EXPECT_EQ(ws.rho_G[1], .75);
    EXPECT_EQ(ws.rho_G[2], .75);
}
