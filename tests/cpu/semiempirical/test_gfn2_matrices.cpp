/// @file tests/cpu/semiempirical/test_gfn2_matrices.cpp
/// @brief Converged molecular GFN2 density and overlap.
#include <array>
#include <cstddef>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
namespace qm = atv_test::semiempirical;

namespace
{
void check_matrices(const GFN2& method, std::size_t n, double electrons)
{
    const auto p = method.last_density_matrix();
    const auto& s = method.last_overlap_matrix();
    ASSERT_EQ(p.shape(), (std::array{n, n}));
    ASSERT_EQ(s.shape(), p.shape());
    double trace = 0.;
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            EXPECT_NEAR(p(i, j), p(j, i), 1e-12);
            EXPECT_EQ(s(i, j), s(j, i));
            trace += p(i, j) * s(j, i);
        }
    }
    EXPECT_NEAR(trace, electrons, 1e-8);
    EXPECT_NEAR(trace, method.last_electron_count(), 1e-8);
}

TEST(GFN2, LastDensityMatrixAndOverlapMatchWaterAndItsRadicalCation)
{
    // tblite 0.8.0 GFN2-xTB, 0 K, accuracy 1e-4, max-iter 500, save-integrals.
    // O (0,0,0), H (.96,0,0), H (-.24,.93,.14) Å, 1.8897261245650618 Bohr/Å.
    // Lower triangles in the reported s,y,z,x,H,H order. The signs of the
    // overlaps with H fix the p axes. Both programs use positive Cartesian p.
    // Sum the two density-matrix channels (4 and 3 e) for spin-polarization 1.
    constexpr std::array<std::size_t, 6> ao{0, 2, 3, 1, 4, 5};
    using Triangle = std::array<double, 21>;
    constexpr Triangle overlap{1.,           0.,          .9999999999,  0.,          0.,          .9999999999,
                               0.,           0.,          0.,           .9999999999, .4432061496, 0.,
                               0.,           .4148812725, 1.0000000001, .4363547020, .3940809661, .0593240164,
                               -.1016983138, .2522834773, 1.0000000001};
    auto frame = qm::make_water();
    frame.span(kAtom_z)[2] = static_cast<StorageReal>(.14);
    frame.box = cpu::Box{};
    cpu::FramePairs pairs(frame, 2., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    const auto check = [&](int charge, double scale, const Triangle& density) {
        SCOPED_TRACE(charge);
        SCOPED_TRACE(scale);
        GFN2 method{charge, charge + 1, DftbBoundary::cluster, scale};
        method.set_convergence(2e-9);
        method.set_max_iter(500);
        method.build({ctx, frame});
        method.launch({ctx, frame, 0, 0, false});
        method.destroy({ctx, frame});
        check_matrices(method, ao.size(), 8. - charge);
        const auto p = method.last_density_matrix();
        const auto& s = method.last_overlap_matrix();
        for (std::size_t i = 0, k = 0; i < ao.size(); ++i)
        {
            for (std::size_t j = 0; j <= i; ++j, ++k)
            {
                EXPECT_NEAR(p(ao[i], ao[j]), density[k], 1e-5) << i << ", " << j;
                EXPECT_NEAR(s(ao[i], ao[j]), overlap[k], 1e-5) << i << ", " << j;
            }
        }
    };
    check(0, 0., {1.6807067644, -.4589472434, 1.1968115192, -.0690888323, -.1209100939, 1.9817984807, -.3662893018,
                  .1568781436,  .0236160646,  1.1018537927, .0752169308,  .0264368401,  .0039797394,  .6469744153,
                  .4340374767,  .0719676188,  .6299542455,  .0948318219,  -.1343522879, -.0673483919, .4373742055});
    check(1, 0., {1.6579121581, -.3687337348, 1.4022339656, -.0555083042, .0605513497,  1.0091152570, -.2948439032,
                  .1257270617,  .0189266545,  1.3464249761, .1254213485,  .0086289942,  .0012989884,  .5337257416,
                  .2485039860,  .1230724409,  .5155625772,  .0776115708,  -.1238819093, -.0300025385, .2487483951});
    check(1, 1., {1.6573845869, -.3689019264, 1.4020809332, -.0555336233, .0605283125,  1.0091117891, -.2949529527,
                  .1258682986,  .0189479159,  1.3462373490, .1246700371,  .0083526892,  .0012573941,  .5325553760,
                  .2504856089,  .1223230105,  .5143626718,  .0774309398,  -.1238649402, -.0297403293, .2507679037});
}

TEST(GFN2, LastDensityMatrixCountsFractionalOccupationsAndEmptyOrbitals)
{
    auto frame = qm::make_h2(2.5);
    frame.box = cpu::Box{};
    cpu::FramePairs pairs(frame, 3., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    GFN2 ion{1, 2, DftbBoundary::cluster, 0., 10000.};
    ion.build({ctx, frame});
    ion.launch({ctx, frame, 0, 0, false});
    check_matrices(ion, 2, 1.);
    // Even/odd normalized orbitals have density eigenvalues f± / (1 ± S12).
    const auto p = ion.last_density_matrix();
    const auto& s = ion.last_overlap_matrix();
    const auto f = ion.last_occupations();
    EXPECT_GT(f[1], 0.);
    EXPECT_NEAR((p(0, 0) + p(0, 1)) * (s(0, 0) + s(0, 1)), f[0], 1e-12);
    EXPECT_NEAR((p(0, 0) - p(0, 1)) * (s(0, 0) - s(0, 1)), f[1], 1e-12);
    ion.destroy({ctx, frame});

    GFN2 empty{2};
    empty.build({ctx, frame});
    empty.launch({ctx, frame, 0, 0, false});
    check_matrices(empty, 2, 0.);
}

TEST(GFN2, LastDensityMatrixAndOverlapRequireConvergedMolecule)
{
    const auto reject = [](const GFN2& method) {
        EXPECT_THROW((void)method.last_density_matrix(), std::logic_error);
        EXPECT_THROW((void)method.last_overlap_matrix(), std::logic_error);
    };
    reject(GFN2{0, 1, DftbBoundary::lattice});
    auto frame = qm::make_water();
    GFN2 method;
    reject(method);
    method.calc_forces(frame);
    check_matrices(method, 6, 8.);
    method.set_electric_field({0., 0., 0.001});
    reject(method);
    method.calc_energy(frame);
    check_matrices(method, 6, 8.);
    method.set_convergence(2e-9);
    reject(method);
    method.calc_energy(frame);
    frame.span(kAtom_atomic_number)[0] = 2;
    EXPECT_THROW(method.calc_energy(frame), std::runtime_error);
    reject(method);
}

TEST(GFN2, LastMatricesInvalidateOnFailureBeforeLaunch)
{
    auto frame = qm::make_h2();
    GFN2 method;
    const auto reject = [&] {
        EXPECT_THROW((void)method.last_density_matrix(), std::logic_error);
        EXPECT_THROW((void)method.last_overlap_matrix(), std::logic_error);
    };
    method.calc_energy(frame);
    check_matrices(method, 2, 2.);
    EXPECT_THROW((void)method.calc_stress(frame), std::invalid_argument);
    reject();

    method.calc_forces(frame);
    check_matrices(method, 2, 2.);
    cpu::Evaluate driver;
    driver.on(evaluate::Phase::evaluate).add_ref(method);
    // No neighbor list. The driver rejects the pass before GFN2::build.
    EXPECT_THROW(driver.run(frame), std::runtime_error);
    reject();
}
} // namespace
