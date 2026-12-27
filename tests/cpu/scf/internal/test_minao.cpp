/// @file tests/cpu/scf/internal/test_minao.cpp
/// @brief Unit tests of free functions `build_minao_density` and
///        `minao_supported` (cpu/scf/internal/minao.h): the MINAO guess
///        density matches `pyscf.scf.hf.init_guess_by_minao`.
///
/// Reference density matrices were snapshot from PySCF 2.12 at tight
/// precision (see tools/gen_minao_data.py for how the MINAO basis itself
/// is extracted). These tests guard against drift in either the basis
/// tables or the projection math.

#include <cmath>
#include <gtest/gtest.h>
#include <vector>

#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/minao.h"

namespace {

using namespace ATV;

// PySCF references (aspirin passes at 1e-6; H2O / CH4 tested tighter).

// H2O / STO-3G / PySCF init_guess_by_minao, nao=7, nelec=10
// Geometry: O 0 0 0.117; H 0 0.757 -0.468; H 0 -0.757 -0.468 (Angstrom)
static const double H2O_MINAO_DM[7 * 7] = {
    2.11337908197014590e+00,  -4.79973766292214721e-01,
    0.00000000000000000e+00,  -3.25724055672623365e-18,
    -1.76517547519777634e-02, -1.69434453890347815e-02,
    -1.69434453890347746e-02, -4.79973766292214721e-01,
    2.05156201076023414e+00,  0.00000000000000000e+00,
    6.90712900417109329e-18,  9.19363602614738790e-02,
    3.93967419847204292e-02,  3.93967419847203390e-02,
    0.00000000000000000e+00,  0.00000000000000000e+00,
    1.29010579746254650e+00,  0.00000000000000000e+00,
    0.00000000000000000e+00,  0.00000000000000000e+00,
    0.00000000000000000e+00,  -3.25724055672623365e-18,
    6.90712900417109329e-18,  0.00000000000000000e+00,
    1.13826807948742537e+00,  -3.54622531772069584e-19,
    1.16370105856916359e-01,  -1.16370105856916248e-01,
    -1.76517547519777634e-02, 9.19363602614738790e-02,
    0.00000000000000000e+00,  -3.50546714664272751e-19,
    1.21567531267627538e+00,  -5.56297267828068584e-02,
    -5.56297267828067821e-02, -1.69434453890347850e-02,
    3.93967419847204292e-02,  0.00000000000000000e+00,
    1.16370105856916359e-01,  -5.56297267828068723e-02,
    9.86470128487628162e-01,  7.23924063198283785e-02,
    -1.69434453890347780e-02, 3.93967419847203321e-02,
    0.00000000000000000e+00,  -1.16370105856916248e-01,
    -5.56297267828067959e-02, 7.23924063198283785e-02,
    9.86470128487628828e-01,
};
static constexpr double H2O_MINAO_TRACE = 9.86089710122942620e+00;

// CH4 / STO-3G / PySCF init_guess_by_minao, nao=9, nelec=10
// Geometry: C 0 0 0; H at ±0.629 each combination (Angstrom)
static const double CH4_MINAO_DM[9 * 9] = {
    2.11881898331868035e+00,  -4.71498063649311405e-01,
    7.76018496297429315e-19,  -1.06874778891259517e-18,
    1.46497343698701572e-18,  -2.14732383218545660e-02,
    -2.14732383218545521e-02, -2.14732383218545764e-02,
    -2.14732383218545382e-02, -4.71498063649311405e-01,
    1.93810436639397121e+00,  3.90814465962203740e-18,
    3.76258571071290647e-18,  -5.61286487105243488e-18,
    6.08393680905694109e-02,  6.08393680905693068e-02,
    6.08393680905694040e-02,  6.08393680905693068e-02,
    7.76018496297429315e-19,  3.90814465962203740e-18,
    5.88287600764368035e-01,  -2.96809870482496723e-18,
    1.30255307032860228e-18,  3.44195617599802398e-02,
    -3.44195617599800802e-02, -3.44195617599801773e-02,
    3.44195617599801773e-02,  -1.06874778891259517e-18,
    3.76258571071290647e-18,  -2.96809870482496723e-18,
    5.88287600764368035e-01,  1.61462840001520809e-18,
    3.44195617599802259e-02,  -3.44195617599801218e-02,
    3.44195617599801842e-02,  -3.44195617599801704e-02,
    1.46497343698701572e-18,  -5.61286487105243488e-18,
    1.30255307032860228e-18,  1.61462840001520809e-18,
    5.88287600764368035e-01,  3.44195617599802189e-02,
    3.44195617599801218e-02,  -3.44195617599801357e-02,
    -3.44195617599801565e-02, -2.14732383218545660e-02,
    6.08393680905694109e-02,  3.44195617599802398e-02,
    3.44195617599802259e-02,  3.44195617599802120e-02,
    9.46041389345102179e-01,  4.85403354477363727e-02,
    4.85403354477362756e-02,  4.85403354477363658e-02,
    -2.14732383218545521e-02, 6.08393680905693068e-02,
    -3.44195617599800732e-02, -3.44195617599801149e-02,
    3.44195617599801218e-02,  4.85403354477363727e-02,
    9.46041389345102512e-01,  4.85403354477363588e-02,
    4.85403354477362617e-02,  -2.14732383218545764e-02,
    6.08393680905694040e-02,  -3.44195617599801773e-02,
    3.44195617599801773e-02,  -3.44195617599801357e-02,
    4.85403354477362756e-02,  4.85403354477363588e-02,
    9.46041389345102401e-01,  4.85403354477363380e-02,
    -2.14732383218545382e-02, 6.08393680905693068e-02,
    3.44195617599801773e-02,  -3.44195617599801773e-02,
    -3.44195617599801565e-02, 4.85403354477363658e-02,
    4.85403354477362617e-02,  4.85403354477363380e-02,
    9.46041389345102401e-01,
};
static constexpr double CH4_MINAO_TRACE = 9.92172150763174443e+00;

cpu::Frame make_water() {
    cpu::Frame f(3);
    // O 0 0 0.117; H 0 0.757 -0.468; H 0 -0.757 -0.468
    f.span(ATV::kAtom_x)[0] = 0.0;
    f.span(ATV::kAtom_y)[0] = 0.0;
    f.span(ATV::kAtom_z)[0] = 0.117;
    f.span(ATV::kAtom_atomic_number)[0] = 8;
    f.span(ATV::kAtom_x)[1] = 0.0;
    f.span(ATV::kAtom_y)[1] = 0.757;
    f.span(ATV::kAtom_z)[1] = -0.468;
    f.span(ATV::kAtom_atomic_number)[1] = 1;
    f.span(ATV::kAtom_x)[2] = 0.0;
    f.span(ATV::kAtom_y)[2] = -0.757;
    f.span(ATV::kAtom_z)[2] = -0.468;
    f.span(ATV::kAtom_atomic_number)[2] = 1;
    f.box = ATV::cpu::Box::cubic(100.0);
    return f;
}

cpu::Frame make_methane() {
    cpu::Frame f(5);
    // C 0 0 0; H at ±0.629 tetrahedral positions
    f.span(ATV::kAtom_x)[0] = 0.0;
    f.span(ATV::kAtom_y)[0] = 0.0;
    f.span(ATV::kAtom_z)[0] = 0.0;
    f.span(ATV::kAtom_atomic_number)[0] = 6;
    f.span(ATV::kAtom_x)[1] = 0.629;
    f.span(ATV::kAtom_y)[1] = 0.629;
    f.span(ATV::kAtom_z)[1] = 0.629;
    f.span(ATV::kAtom_atomic_number)[1] = 1;
    f.span(ATV::kAtom_x)[2] = -0.629;
    f.span(ATV::kAtom_y)[2] = -0.629;
    f.span(ATV::kAtom_z)[2] = 0.629;
    f.span(ATV::kAtom_atomic_number)[2] = 1;
    f.span(ATV::kAtom_x)[3] = -0.629;
    f.span(ATV::kAtom_y)[3] = 0.629;
    f.span(ATV::kAtom_z)[3] = -0.629;
    f.span(ATV::kAtom_atomic_number)[3] = 1;
    f.span(ATV::kAtom_x)[4] = 0.629;
    f.span(ATV::kAtom_y)[4] = -0.629;
    f.span(ATV::kAtom_z)[4] = -0.629;
    f.span(ATV::kAtom_atomic_number)[4] = 1;
    f.box = ATV::cpu::Box::cubic(100.0);
    return f;
}

// Compare an atomiverse density to a PySCF reference to the given tolerance.
void expect_matches_pyscf(const cpu::scf::RealMatrix& atv, const double* ref,
                          int n, double tol) {
    double max_diff = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            ASSERT_TRUE(std::isfinite(atv(i, j)));
            double d = std::abs(atv(i, j) - ref[i * n + j]);
            if (d > max_diff)
                max_diff = d;
        }
    EXPECT_LT(max_diff, tol) << "max |atv-pyscf| exceeds tolerance";
}

} // namespace

// H2O (7 AOs) and CH4 (9 AOs) / STO-3G: element-wise to 1e-6 and Tr(PS).
TEST(Minao, BuildMinaoDensityMatchesPyscf) {
    {
        // PySCF 2.15.1, spherical water in regressions/scf/rks/REFERENCE.md.
        const cpu::scf::internal::IntegralWorkspace pack{
            make_water(), cpu::scf::BasisSet::Def2SVP, 0, false};
        ASSERT_TRUE(cpu::scf::minao_supported(pack, nullptr, true));
        const auto density = cpu::scf::build_minao_density(pack);
        EXPECT_NEAR(xt::sum(density * pack.S)(), 9.986265399988273, 1e-9);
    }
    // PySCF 2.15.1, regressions/scf/uhf/minao-pyscf-2.15.1.jsonl.
    struct Pin {
        int z;
        double distance;
        double trace;
        std::vector<double> density;
        int second_z = 1;
    };
    // clang-format off
    const Pin pins[] = {
        {2, 0, 1.9918919145618994, {
            1.991891914562,
        }},
        {3, 0, 2.95072916626319, {
            2.047381195129, -0.2253321758313, 0, 0, 0,
            -0.2253321758313, 1.012019663702, 0, 0, 0,
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,
        }},
        {4, 0, 3.9559753628938616, {
            2.137580929267, -0.5400325186566, 0, 0, 0,
            -0.5400325186566, 2.098689956612, 0, 0, 0,
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,
        }},
        {5, 0, 4.920782947312721, {
            2.151742484435, -0.5701974265714, 0, 0, 0,
            -0.5701974265714, 2.127464478177, 0, 0, 0,
            0, 0, 0.316238669814, 0, 0,
            0, 0, 0, 0.316238669814, 0,
            0, 0, 0, 0, 0.316238669814,
        }},
        {2, 0.77, 2.97995189850125, {
            1.92536703969, 0.08276708819165,
            0.08276708819165, 0.9652281056721,
        }},
        {3, 1.6, 3.946249071454814, {
            2.047521883315, -0.2269034812044, 0, 0, -0.001318643757558, -0.0009954308703972,
            -0.2269034812044, 1.032128653924, 0, 0, 0.01332254716922, 0.07981774475478,
            0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0,
            -0.001318643757558, 0.01332254716922, 0, 0, 0.004796935618532, 0.06325549790096,
            -0.0009954308703972, 0.07981774475478, 0, 0, 0.06325549790096, 0.8433755351281,
        }},
        {4, 1.34, 4.9487263600945655, {
            2.135113516347, -0.5264437356809, 0, 0, 0.01205126815695, -0.02955196660901,
            -0.5264437356809, 2.052576242554, 0, 0, -0.02618620125362, 0.1404267090962,
            0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0,
            0.01205126815695, -0.02618620125362, 0, 0, 0.002126968928559, 0.03729596797666,
            -0.02955196660901, 0.1404267090962, 0, 0, 0.03729596797666, 0.8678488297852,
        }},
        {5, 1.23, 5.915337915081485, {
            2.147023028293, -0.5476492634859, 0, 0, 0.0193734420184, -0.04094472646868,
            -0.5476492634859, 2.045414481127, 0, 0, -0.06056946883366, 0.1507621143849,
            0, 0, 0.316238669814, 0, 0, 0,
            0, 0, 0, 0.316238669814, 0, 0,
            0.0193734420184, -0.06056946883366, 0, 0, 0.2799244183463, 0.04860518098871,
            -0.04094472646868, 0.1507621143849, 0, 0, 0.04860518098871, 0.9270321990015,
        }},
        {8, 0.96966, 8.860768435337889, {
            2.115284498142, -0.4894534447382, 0, 0, 0.0155454339486, -0.02021862426406,
            -0.4894534447382, 2.081075648099, 0, 0, -0.08044967319954, 0.05783446223224,
            0, 0, 1.290105797463, 0, 0, 0,
            0, 0, 0, 1.290105797463, 0, 0,
            0.0155454339486, -0.08044967319954, 0, 0, 1.181938293981, 0.1178042547268,
            -0.02021862426406, 0.05783446223224, 0, 0, 0.1178042547268, 0.9904378629585,
        }},
        {8, 1.2075, 15.753355410762508, {
            2.116377437254, -0.4969921749471, 0, 0, 0.009076220025907, 0.003135822716942, -0.01539894467283, 0, 0, 0.009082920558505,
            -0.4969921749471, 2.124983695966, 0, 0, -0.03198541988975, -0.01539894467284, 0.03980619962954, 0, 0, -0.09738638991609,
            0, 0, 1.277092678187, 0, 0, 0, 0, 0.09724022340276, 0, 0,
            0, 0, 0, 1.277092678187, 0, 0, 0, 0, 0.09724022340276, 0,
            0.009076220025907, -0.03198541988975, 0, 0, 1.222823207664, -0.009082920558514, 0.0973863899161, 0, 0, 0.02776470697495,
            0.003135822716942, -0.01539894467284, 0, 0, -0.009082920558514, 2.116377437254, -0.4969921749471, 0, 0, -0.009076220025924,
            -0.01539894467283, 0.03980619962954, 0, 0, 0.0973863899161, -0.4969921749471, 2.124983695966, 0, 0, 0.03198541988976,
            0, 0, 0.09724022340276, 0, 0, 0, 0, 1.277092678187, 0, 0,
            0, 0, 0, 0.09724022340276, 0, 0, 0, 0, 1.277092678187, 0,
            0.009082920558505, -0.09738638991609, 0, 0, 0.02776470697495, -0.009076220025924, 0.03198541988976, 0, 0, 1.222823207664,
        }, 8},
    };
    // clang-format on
    for (const auto& pin : pins) {
        SCOPED_TRACE(pin.z);
        cpu::Frame frame(pin.distance ? 2 : 1);
        frame.span(kAtom_atomic_number)[0] = pin.z;
        if (pin.distance) {
            frame.span(kAtom_atomic_number)[1] = pin.second_z;
            frame.span(kAtom_z)[1] = pin.distance;
        }
        const int charge = pin.z == 2 && pin.distance ? 1 : 0;
        const cpu::scf::internal::IntegralWorkspace pack{
            frame, cpu::scf::BasisSet::STO3G, charge};
        ASSERT_TRUE(cpu::scf::minao_supported(pack));
        const auto density = cpu::scf::build_minao_density(pack);
        ASSERT_EQ(density.size(), pin.density.size());
        // PySCF normalizes the rounded STO-3G contractions. Change AO
        // coordinates by D P D, D_ii = sqrt(S_ii), preserving Tr(P S).
        auto normalized = density;
        for (int i = 0; i < pack.n_basis; ++i)
            for (int j = 0; j < pack.n_basis; ++j)
                normalized(i, j) *= std::sqrt(pack.S(i, i) * pack.S(j, j));
        expect_matches_pyscf(normalized, pin.density.data(), pack.n_basis,
                             1e-9);
        EXPECT_NEAR(xt::sum(density * pack.S)(), pin.trace, 1e-9);
        for (int i = 0; i < pack.n_basis; ++i)
            for (int j = 0; j < i; ++j)
                EXPECT_NEAR(density(i, j), density(j, i), 1e-14);
    }
    // PySCF 2.15.1 minao-second-row pins, Cartesian 6-31G.
    struct AtomicPin {
        int z;
        double trace, first, last;
    };
    for (const auto& pin : {AtomicPin{11, 10.99943909491162, 2.1136669423210215,
                                      6.0217960155632415e-06},
                            AtomicPin{17, 16.994691656270504, 2.165036718040385,
                                      0.2716060220217136}}) {
        SCOPED_TRACE(pin.z);
        cpu::Frame frame(1);
        frame.span(kAtom_atomic_number)[0] = pin.z;
        const cpu::scf::internal::IntegralWorkspace pack{
            frame, cpu::scf::BasisSet::Pople631G, 0, false};
        ASSERT_TRUE(cpu::scf::minao_supported(pack));
        const auto density = cpu::scf::build_minao_density(pack);
        ASSERT_EQ(pack.n_basis, 13);
        EXPECT_NEAR(density(0, 0) * pack.S(0, 0), pin.first, 1e-9);
        EXPECT_NEAR(density(12, 12) * pack.S(12, 12), pin.last, 1e-9);
        EXPECT_NEAR(xt::sum(density * pack.S)(), pin.trace, 1e-9);
    }
    {
        auto frame = make_water();
        auto integrals = cpu::scf::internal::IntegralWorkspace{
            frame, cpu::scf::BasisSet::STO3G, 0,
            /*compute_eri=*/false};
        auto P = cpu::scf::build_minao_density(integrals);

        ASSERT_EQ(P.shape(0), 7u);
        ASSERT_EQ(P.shape(1), 7u);
        expect_matches_pyscf(P, H2O_MINAO_DM, 7, 1e-6);

        const double trace_PS = xt::sum(P * integrals.S)();
        EXPECT_NEAR(trace_PS, H2O_MINAO_TRACE, 1e-6);
    }
    {
        auto frame = make_methane();
        auto integrals = cpu::scf::internal::IntegralWorkspace{
            frame, cpu::scf::BasisSet::STO3G, 0,
            /*compute_eri=*/false};
        auto P = cpu::scf::build_minao_density(integrals);

        ASSERT_EQ(P.shape(0), 9u);
        ASSERT_EQ(P.shape(1), 9u);
        expect_matches_pyscf(P, CH4_MINAO_DM, 9, 1e-6);

        const double trace_PS = xt::sum(P * integrals.S)();
        EXPECT_NEAR(trace_PS, CH4_MINAO_TRACE, 1e-6);
    }
}

TEST(Minao, BuildMinaoDensityIsSymmetric) {
    auto integrals = cpu::scf::internal::IntegralWorkspace{
        make_water(), cpu::scf::BasisSet::STO3G, 0, false};
    auto P = cpu::scf::build_minao_density(integrals);
    for (int i = 0; i < static_cast<int>(P.shape(0)); ++i)
        for (int j = 0; j < i; ++j)
            EXPECT_NEAR(P(i, j), P(j, i), 1e-14);
}

TEST(Minao, MinaoSupportedAcceptsWater) {
    auto frame_h2o = make_water();
    auto integrals_h2o = cpu::scf::internal::IntegralWorkspace{
        frame_h2o, cpu::scf::BasisSet::STO3G, 0, false};
    EXPECT_TRUE(cpu::scf::minao_supported(integrals_h2o));
}

TEST(Minao, MinaoSupportedRejectsMissingDataAndUnsupportedPacks) {
    using namespace cpu::scf;
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 18;
    const cpu::scf::internal::IntegralWorkspace argon{frame,
                                                      BasisSet::Pople631G};
    int missing_z = 0;
    EXPECT_FALSE(minao_supported(argon, &missing_z));
    EXPECT_EQ(missing_z, 18);
    EXPECT_THROW(build_minao_density(argon), std::runtime_error);
    const auto water = make_water();
    const cpu::scf::internal::IntegralWorkspace spherical{water,
                                                          BasisSet::Def2SVP};
    EXPECT_FALSE(minao_supported(spherical, &missing_z));
    EXPECT_EQ(missing_z, 0);
    cpu::scf::internal::IntegralWorkspace ecp{water, BasisSet::STO3G};
    ecp.has_ecp = true;
    missing_z = 18;
    EXPECT_FALSE(minao_supported(ecp, &missing_z));
    EXPECT_EQ(missing_z, 0);
}

TEST(Minao, BuildMinaoDensityProjectsIntoSphericalMetric) {
    using namespace cpu::scf;
    const cpu::scf::internal::IntegralWorkspace pack{make_water(),
                                                     BasisSet::Def2SVP};
    ASSERT_TRUE(pack.spherical());
    ASSERT_TRUE(minao_supported(pack, nullptr, true));
    const auto density = build_minao_density(pack);
    ASSERT_EQ(density.shape(), pack.S.shape());
    // PySCF 2.15.1 scf.hf.init_guess_by_minao, spherical def2-SVP water.
    EXPECT_NEAR(xt::sum(density * pack.S)(), 9.986265399988273, 1e-6);
    EXPECT_NEAR(std::sqrt(xt::sum(density * density)()), 3.1506766448927674,
                1e-6);
}

TEST(Minao, BuildMinaoDensityRejectsSingularOverlap) {
    cpu::scf::internal::IntegralWorkspace pack{make_water(),
                                               cpu::scf::BasisSet::STO3G};
    pack.S.fill(0);
    EXPECT_THROW(cpu::scf::build_minao_density(pack), std::runtime_error);
}

TEST(Minao, BuildMinaoDensityOmitsGhostOccupations) {
    cpu::Frame frame(2);
    frame.span(kAtom_atomic_number)[0] = 2;
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_z)[1] = 0.77;
    const cpu::scf::internal::IntegralWorkspace pack{
        frame, cpu::scf::BasisSet::STO3G, 0, false, {}, {1}};
    ASSERT_TRUE(cpu::scf::minao_supported(pack));
    const auto p = cpu::scf::build_minao_density(pack);
    // Only the He column remains, hence a rank-one density on two AOs.
    EXPECT_NEAR(p(0, 0) * p(1, 1), p(0, 1) * p(1, 0), 1e-14);
    EXPECT_GT(xt::sum(p * pack.S)(), 1.9);
    EXPECT_LT(xt::sum(p * pack.S)(), 2.0);
    const cpu::scf::internal::IntegralWorkspace ghosts{
        frame, cpu::scf::BasisSet::STO3G, 0, false, {}, {0, 1}};
    EXPECT_EQ(xt::sum(xt::abs(cpu::scf::build_minao_density(ghosts)))(), 0);
}
