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
        // Surface points enter and leave the cavity as the atoms move, and the
        // energy jumps there. The step is too short to meet such a point.
        constexpr double z = 1.0;
        constexpr double h = 2e-5;
        const double slope = (energy(z + h) - energy(z - h)) / (2 * h);
        auto frame = hydroxide(z);
        method.calc_forces(frame);
        EXPECT_NEAR(frame.span(kAtom_fz)[1], -slope, 2e-5);
        EXPECT_NEAR(frame.span(kAtom_fz)[0], slope, 2e-5);
        EXPECT_LT(method.e_solvent(), 0);
    }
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
