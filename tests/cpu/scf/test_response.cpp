/// @file tests/cpu/scf/test_response.cpp
/// @brief Unit tests of response methods and their reference requirements.

#ifdef ATV_HAS_HF

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string_view>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/post_hf.h"
#include "atomiverse/cpu/scf/response.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/rks.h"
#include "atomiverse/cpu/scf/rohf.h"
#include "atomiverse/cpu/scf/solvent.h"
#include "atomiverse/cpu/scf/uhf.h"

using namespace ATV;

TEST(Polarizability, RunRejectsReferenceThatHasNotRun)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    EXPECT_THROW(static_cast<void>(cpu::scf::Polarizability<cpu::scf::RHF>{rhf}.run()), std::runtime_error);
    cpu::scf::UHF uhf{cpu::scf::BasisSet::STO3G, 5, 4, 1};
    EXPECT_THROW(static_cast<void>(cpu::scf::Polarizability{uhf}.run()), std::runtime_error);
}

namespace
{
// Seed only the two flags read by the response guard. The last loop stays
// converged when a setter withdraws its result, so convergence alone cannot
// explain the rejection. No integrals or SCF iterations are needed.
template <typename Method>
class RetainedReference : public Method
{
  public:
    RetainedReference() : Method{cpu::scf::BasisSet::STO3G, 1, 0, 1} {}

    void mark_ready()
    {
        this->mutable_outer_status().converged = true;
        // The method owns a mutable bool and shares a read-only view with observers.
        *std::const_pointer_cast<bool>(this->result_handle().ready) = true;
    }
};
} // namespace

TEST(Polarizability, RunRejectsUhfAfterDisablingX2c)
{
    using namespace cpu::scf;
    RetainedReference<UHF> uhf;
    uhf.set_x2c(true);
    uhf.mark_ready();
    ASSERT_TRUE(uhf.has_result());
    const auto outputs = uhf.result_handle();
    Polarizability<UHF> response{uhf};
    uhf.set_x2c(true);
    EXPECT_TRUE(*outputs.ready);
    uhf.set_x2c(false);
    EXPECT_FALSE(*outputs.ready);
    ASSERT_FALSE(uhf.has_result());
    ASSERT_TRUE(uhf.converged());
    EXPECT_THROW(static_cast<void>(response.run()), std::runtime_error);
    uhf.mark_ready();
    EXPECT_TRUE(*outputs.ready);
}

TEST(Polarizability, RunRejectsUhfAfterDisablingDensityFitting)
{
    using namespace cpu::scf;
    RetainedReference<UHF> uhf;
    uhf.set_density_fitting(RI::JK);
    uhf.mark_ready();
    ASSERT_TRUE(uhf.has_result());
    uhf.set_density_fitting(RI::None);
    ASSERT_FALSE(uhf.has_result());
    ASSERT_TRUE(uhf.converged());
    EXPECT_THROW(static_cast<void>(Polarizability<UHF>{uhf}.run()), std::runtime_error);
}

TEST(Polarizability, RunRejectsUhfAfterClearingMom)
{
    using namespace cpu::scf;
    RetainedReference<UHF> uhf;
    const RealMatrix c = {{1., 0.}, {0., 1.}};
    const RealVector eps = {-0.5, 0.5};
    uhf.mark_ready();
    ASSERT_TRUE(uhf.has_result());
    uhf.set_mom(MomStyle::IMOM, {c, eps, {1., 0.}, 1, c, eps, {0., 0.}, 0});
    EXPECT_FALSE(uhf.has_result());
    uhf.mark_ready();
    ASSERT_TRUE(uhf.has_result());
    uhf.clear_mom();
    ASSERT_FALSE(uhf.has_result());
    ASSERT_TRUE(uhf.converged());
    EXPECT_THROW(static_cast<void>(Polarizability<UHF>{uhf}.run()), std::runtime_error);
}

TEST(Stability, RunRejectsReferenceThatHasNotRun)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    using Stab = cpu::scf::Stability<cpu::scf::RHF>;
    EXPECT_THROW(static_cast<void>(Stab{rhf}.run()), std::runtime_error);
}

TEST(Stability, RunRejectsRohfAfterSwitchingFromCfmmToDirect)
{
    using namespace cpu::scf;
    RetainedReference<ROHF> rohf;
    rohf.set_coulomb(Coulomb::CFMM);
    rohf.mark_ready();
    Stability<ROHF> analysis{rohf};
    rohf.set_coulomb(Coulomb::CFMM);
    ASSERT_TRUE(rohf.has_result());
    rohf.set_coulomb(Coulomb::Direct);
    ASSERT_TRUE(rohf.converged());
    ASSERT_FALSE(rohf.has_result());
    EXPECT_THROW(static_cast<void>(analysis.run()), std::runtime_error);
}

TEST(Hessian, RunRejectsDensityFittedRHFBeforeSCF)
{
    using namespace cpu::scf;
    cpu::Frame frame(1);
    RHF rhf{BasisSet::STO3G};
    for (auto fit : {RI::J, RI::JK})
    {
        rhf.set_density_fitting(fit);
        try
        {
            Hessian{rhf}.run(frame);
            FAIL() << "Expected RI rejection before reading the incomplete Frame";
        }
        catch (const std::runtime_error& error)
        {
            EXPECT_NE(std::string_view(error.what()).find("density fitting"), std::string_view::npos);
        }
    }
}

TEST(Hessian, RunRejectsUnsupportedMP2ReferencesBeforeSCF)
{
    using namespace cpu::scf;
    cpu::Frame frame(1);
    RHF rhf{BasisSet::STO3G};
    MP2 mp{rhf};
    Hessian h{mp};
    mp.set_frozen(1);
    EXPECT_THROW(h.run(frame), std::invalid_argument);
    mp.set_frozen(0);
    mp.set_spin_scaling(1, 0);
    EXPECT_THROW(h.run(frame), std::invalid_argument);
    mp.set_spin_scaling(1, 1);
    rhf.set_density_fitting(RI::JK);
    EXPECT_THROW(h.run(frame), std::invalid_argument);
    rhf.set_density_fitting(RI::None);
    rhf.set_periodic(true);
    EXPECT_THROW(h.run(frame), std::invalid_argument);

    WithSolvent<RHF> solvated{RHF{BasisSet::STO3G}, SolventModel::CPCM, 78.4};
    MP2 mp_pcm{solvated.mf()};
    try
    {
        Hessian{mp_pcm}.run(frame);
        FAIL() << "Expected rejection before SCF";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_STREQ(error.what(), "MP2 Hessian does not support continuum solvation");
    }
}

TEST(Hessian, RunRejectsUnsupportedUMP2ReferencesBeforeSCF)
{
    using namespace cpu::scf;
    cpu::Frame frame(1);
    UHF uhf{BasisSet::STO3G, 5, 4};
    MP2 mp{uhf};
    Hessian h{mp};
    mp.set_frozen(1);
    EXPECT_THROW(h.run(frame), std::invalid_argument);
    mp.set_frozen(0);
    mp.set_spin_scaling(1.2, 1);
    EXPECT_THROW(h.run(frame), std::invalid_argument);
    mp.set_spin_scaling(1, 1);
    uhf.set_density_fitting(RI::JK);
    EXPECT_THROW(h.run(frame), std::invalid_argument);
    uhf.set_density_fitting(RI::None);
    uhf.set_external_field({0., 0., 0.1});
    EXPECT_THROW(h.run(frame), std::invalid_argument);
    uhf.set_external_field({});
    uhf.set_ghost_atoms({0});
    EXPECT_THROW(h.run(frame), std::invalid_argument);
    UHF spherical{BasisSet::Def2SVP, 5, 4};
    MP2 spherical_mp{spherical};
    EXPECT_THROW(Hessian{spherical_mp}.run(frame), std::invalid_argument);
}

// The displaced solves must see the settings of the reference.
TEST(Hessian, RunDifferentiatesForcesOfTheConfiguredMethod)
{
    using namespace cpu::scf;
    RKS method{BasisSet::STO3G, cpu::xc::XCType::PBE};
    method.set_convergence(1e-11);
    method.set_exact_exchange(0.8);
    const auto h2 = [](double bond) {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(20.0);
        for (int i = 0; i < 2; ++i)
        {
            f.span(kAtom_atomic_number)[i] = 1;
            f.span(kAtom_mass)[i] = 1.008;
        }
        f.span(kAtom_z)[1] = bond;
        return f;
    };
    const auto force = [&](double bond) {
        auto f = h2(bond);
        return method.calc_forces(f).forces(1, 2);
    };
    constexpr double bond = 0.74;
    constexpr double h = 1e-3;
    const double expected = -(force(bond + h) - force(bond - h)) / (2 * h);
    auto frame = h2(bond);
    const auto result = Hessian{method}.run(frame);
    EXPECT_NEAR(result.hessian(5, 5), expected, 1e-3 * std::abs(expected));
}

#endif // ATV_HAS_HF
