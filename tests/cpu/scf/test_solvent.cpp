/// @file tests/cpu/scf/test_solvent.cpp
/// @brief Unit tests of cpu/scf/solvent.h: a mean-field method in a continuum.

#ifdef ATV_HAS_HF

#include <cmath>
#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/solvent.h"

using namespace ATV;

namespace
{

cpu::Frame hydroxide(double z)
{
    cpu::Frame f(2);
    units::annotate(f, "metal");
    f.box = cpu::Box::cubic(30.0);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_x)[i] = 0.1 * i;
        f.span(kAtom_y)[i] = 0.05 * i;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.span(kAtom_atomic_number)[0] = 8;
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_mass)[0] = 15.999;
    f.span(kAtom_mass)[1] = 1.008;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_z)[1] = z;
    return f;
}

cpu::scf::WithSolvent<cpu::scf::RHF> in_water(cpu::scf::SolventModel model)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/-1};
    rhf.set_convergence(1e-12);
    return {std::move(rhf), model, 78.4};
}

} // namespace

TEST(WithSolvent, ConstructorAndSettersRejectNonpositiveCavityValues)
{
    using namespace cpu::scf;
    for (double bad : {0., -1., static_cast<double>(NAN), static_cast<double>(INFINITY)})
    {
        EXPECT_THROW(WithSolvent<RHF>(RHF{BasisSet::STO3G}, SolventModel::CPCM, bad), std::invalid_argument);
        EXPECT_THROW(in_water(SolventModel::CPCM).set_radii_scale(bad), std::invalid_argument);
    }
}

TEST(WithSolvent, SetNonequilibriumRequiresMatchingEquilibriumCpcm)
{
    using namespace cpu::scf;
    auto reference = in_water(SolventModel::CPCM);
    auto target = in_water(SolventModel::CPCM);
    auto frame = hydroxide(0.95);
    EXPECT_THROW(target.set_nonequilibrium(reference, 2), std::runtime_error);
    ASSERT_TRUE(reference.calc_energy(frame).converged);
    EXPECT_THROW(reference.set_nonequilibrium(reference, 2), std::invalid_argument);
    for (auto model : {SolventModel::COSMO, SolventModel::IEFPCM})
        EXPECT_THROW(in_water(model).set_nonequilibrium(reference, 2), std::invalid_argument);
    target.set_nonequilibrium(reference, 2);
    EXPECT_THROW(target.mf().calc_forces(frame), std::invalid_argument);
    ASSERT_TRUE(target.calc_energy(frame).converged);
    EXPECT_THROW(reference.set_nonequilibrium(target, 2), std::invalid_argument);
    reference.set_radii_scale(1.1);
    EXPECT_FALSE(reference.mf().has_result());
    EXPECT_THROW((void)reference.e_solvent(), std::runtime_error);
    EXPECT_THROW(in_water(SolventModel::CPCM).set_nonequilibrium(reference, 2), std::invalid_argument);
}

TEST(WithSolvent, CalcForcesIsTheNegativeEnergySlope)
{
    for (auto model : {cpu::scf::SolventModel::CPCM, cpu::scf::SolventModel::IEFPCM})
    {
        auto method = in_water(model);
        const auto energy = [&](double z) {
            auto f = hydroxide(z);
            method.calc_energy(f);
            return f.meta.get(kEnergy);
        };
        // Surface points of both spheres pass through the seam within these steps.
        constexpr double h = 2e-3;
        for (double z : {0.9, 1.0, 1.13})
        {
            const double slope =
                (8 * (energy(z + h) - energy(z - h)) - (energy(z + 2 * h) - energy(z - 2 * h))) / (12 * h);
            auto frame = hydroxide(z);
            method.calc_forces(frame);
            EXPECT_NEAR(frame.span(kAtom_fz)[1], -slope, 2e-5) << z;
            EXPECT_NEAR(frame.span(kAtom_fz)[0], slope, 2e-5) << z;
            EXPECT_LT(method.e_solvent(), 0);
        }
    }
}

// PySCF 2.14.0, RHF/6-31G* (Cartesian d), solvent.PCM: method "IEF-PCM", eps 78.4, vdw_scale 1.2,
// lebedev_order 29 (302 points), conv_tol 1e-10: with_solvent.e and e_tot. It switches the surface points the same way,
// but the electrons also see each surface charge as a Gaussian: the shift, (π/ξ²) times the density there, is about 1e-5 Ha.
TEST(WithSolvent, CalcEnergyMatchesPyscfForIefPcmWater)
{
    cpu::Frame frame(3);
    units::annotate(frame, "metal");
    frame.box = cpu::Box::cubic(30.0);
    const double position[3][3] = {{0, 0, 0.1173}, {0, 0.7572, -0.4692}, {0, -0.7572, -0.4692}};
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i == 0 ? 8 : 1;
        frame.span(kAtom_x)[i] = position[i][0];
        frame.span(kAtom_y)[i] = position[i][1];
        frame.span(kAtom_z)[i] = position[i][2];
        frame.span(kAtom_tag)[i] = i + 1;
    }
    cpu::scf::RHF rhf{cpu::scf::BasisSet::Pople631Gs};
    rhf.set_convergence(1e-10);
    cpu::scf::WithSolvent<cpu::scf::RHF> method{std::move(rhf), cpu::scf::SolventModel::IEFPCM, 78.4};
    method.calc_energy(frame);
    EXPECT_NEAR(method.e_solvent(), -0.01265803490853, 1.2e-5);
    EXPECT_NEAR(method.mf().energy(), -76.022025167150, 1.2e-5);
}

TEST(WithSolvent, CalcEnergyOfAConstFrameGivesTheSameEnergy)
{
    auto method = in_water(cpu::scf::SolventModel::CPCM);
    auto frame = hydroxide(0.95);
    method.calc_energy(frame);
    const double total = method.mf().energy();
    const double solvent = method.e_solvent();
    const auto& geometry = frame;
    method.calc_energy(geometry);
    EXPECT_NEAR(method.mf().energy(), total, 1e-9);
    EXPECT_NEAR(method.e_solvent(), solvent, 1e-9);
}

TEST(WithSolvent, ConstructorAndSetRadiiScaleRejectNonPositiveValues)
{
    using namespace cpu::scf;
    EXPECT_THROW((WithSolvent<RHF>{RHF{BasisSet::STO3G}, SolventModel::CPCM, 0}), std::invalid_argument);
    auto method = in_water(SolventModel::CPCM);
    EXPECT_THROW(method.set_radii_scale(0), std::invalid_argument);
}

// f(eps) = (eps - 1)/(eps + x) is smaller for COSMO (x = 1/2) than for C-PCM (x = 0).
TEST(WithSolvent, CosmoScreensLessThanCpcm)
{
    auto frame = hydroxide(0.95);
    const auto solvation = [&](cpu::scf::SolventModel model) {
        cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/-1};
        cpu::scf::WithSolvent<cpu::scf::RHF> method{std::move(rhf), model, 2.0};
        method.calc_energy(frame);
        return method.e_solvent();
    };
    EXPECT_GT(solvation(cpu::scf::SolventModel::COSMO), 0.9 * solvation(cpu::scf::SolventModel::CPCM));
}

#endif // ATV_HAS_HF
