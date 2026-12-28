#include "atomiverse/cuda/observe/esp_charges.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "esp_charges_helpers.h"
#include <algorithm>

using ATV::cuda::ChelpgCharges;
using ATV::cuda::MKCharges;

TEST(MKCharges, FitPotentialMatchesCpu) {
    compare_potential(MKCharges{}, ATV::cpu::MKCharges{});
}
TEST(MKCharges, FitPotentialCancelsOppositeErrorsAtOneProbe) {
    check_inconsistent_samples(MKCharges{});
}

TEST(MKCharges, FitPotentialHoldsNonzeroTotalChargeExactly) {
    check_ion(MKCharges{});
}
TEST(MKCharges, FitPotentialReturnsMinimumNormForCoincidentSites) {
    check_coincident(MKCharges{}, 0);
    check_coincident(MKCharges{}, 1e-9);
}
TEST(MKCharges, FitPotentialConvertsDeclaredUnits) { check_units(MKCharges{}); }
TEST(MKCharges, FitPotentialRejectsMismatchedSamples) {
    check_mismatch(MKCharges{});
}

TEST(ChelpgCharges, FitPotentialMatchesCpu) {
    compare_potential(ChelpgCharges{}, ATV::cpu::ChelpgCharges{});
}
TEST(ChelpgCharges, FitPotentialCancelsOppositeErrorsAtOneProbe) {
    check_inconsistent_samples(ChelpgCharges{});
}

TEST(ChelpgCharges, FitPotentialHoldsNonzeroTotalChargeExactly) {
    check_ion(ChelpgCharges{});
}
TEST(ChelpgCharges, FitPotentialReturnsMinimumNormForCoincidentSites) {
    check_coincident(ChelpgCharges{}, 0);
    check_coincident(ChelpgCharges{}, 1e-9);
}
TEST(ChelpgCharges, FitPotentialConvertsDeclaredUnits) {
    check_units(ChelpgCharges{});
}
TEST(ChelpgCharges, FitPotentialRejectsMismatchedSamples) {
    check_mismatch(ChelpgCharges{});
}

TEST(MKCharges, GridMatchesCpuForRepeatedSamplingPatterns) {
    auto f = h2o_frame();
    const MKCharges model{{1.25, 1.75, 1.25}, 1.7};
    const ATV::cpu::MKCharges host{model.shell_scales, model.density_per_ang2};
    EXPECT_EQ(model.grid(f), host.grid(f));
}

TEST(MKCharges, FitKeepsAMoleculeAcrossTheCellFaceWhole) {
    ATV::cpu::Frame f(2);
    f.box = ATV::cpu::Box::cubic(32);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_atomic_number)[i] = 2 - i;
        f.span(kAtom_x)[i] = 0.25 - i;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
    }
    ATV::cuda::scf::RHF method{ATV::cpu::scf::BasisSet::STO3G, 1};
    const MKCharges model;
    const auto whole = model.fit(method, f);
    f.span(kAtom_x)[1] += 32;
    for (int k = 0; k < 6; ++k)
        f.span(kAtom_image)[k] = k == 3 ? -1 : 0;
    const auto wrapped = model.fit(method, f);
    ASSERT_EQ(wrapped.size(), whole.size());
    for (size_t i = 0; i < whole.size(); ++i)
        EXPECT_NEAR(wrapped[i], whole[i], 1e-7);
}

TEST(ChelpgCharges, GridMatchesCpuAtInclusiveEndpoint) {
    auto f = h2o_frame();
    const ChelpgCharges model{0.4, 2.4};
    const ATV::cpu::ChelpgCharges host{model.spacing_ang, model.band_ang};
    EXPECT_EQ(model.grid(f), host.grid(f));
}

TEST(ChelpgCharges, GridRetainsHydrogenBondiBoundary) {
    ATV::cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 1;
    f.span(kAtom_x)[0] = f.span(kAtom_y)[0] = f.span(kAtom_z)[0] = 0.0;
    const ChelpgCharges model{0.4, 2.4};
    const ATV::cpu::ChelpgCharges host{model.spacing_ang, model.band_ang};
    const auto grid = host.grid(f);
    // Lattice index (7, 4, 4) lies at the 1.2 Å hydrogen radius.
    const std::array<double, 3> probe{std::fma(7., 0.4, -2.4),
                                      std::fma(4., 0.4, -2.4),
                                      std::fma(4., 0.4, -2.4)};
    EXPECT_NE(std::find(grid.begin(), grid.end(), probe), grid.end());
    EXPECT_EQ(model.grid(f), grid);
}
