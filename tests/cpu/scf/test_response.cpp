/// @file tests/cpu/scf/test_response.cpp
/// @brief Unit tests of response methods and their reference requirements.

#ifdef ATV_HAS_HF

#include <array>
#include <cmath>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string_view>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/scf/post_hf.h"
#include "atomiverse/cpu/scf/response.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/rks.h"
#include "atomiverse/cpu/scf/rohf.h"
#include "atomiverse/cpu/scf/solvent.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "atomiverse/cpu/scf/uks.h"
#include "support/reference.h"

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

TEST(Hessian, GridResponseReportsConstructorChoice)
{
    using namespace cpu::scf;
    UKS ks{BasisSet::STO3G, 5, 4};
    const Hessian moving{ks};
    const Hessian fixed{ks, false};
    EXPECT_TRUE(moving.grid_response());
    EXPECT_FALSE(fixed.grid_response());
}

namespace
{
constexpr double to_atomic_curvature = units::kBohrInAngstrom * units::kBohrInAngstrom / units::kHartreeInEv;

// O at the origin. OH (doublet) along [1,1,0] and O2 (triplet) along [2,-3,6], lengths in Å.
void prepare_uks_dimer(cpu::Frame& frame, cpu::scf::UKS& ks, int second_z)
{
    const bool oh = second_z == 1;
    frame.box = cpu::Box::cubic(20.);
    frame.span(kAtom_atomic_number)[0] = 8;
    frame.span(kAtom_atomic_number)[1] = second_z;
    frame.span(kAtom_mass)[0] = 15.999;
    frame.span(kAtom_mass)[1] = oh ? 1.008 : 15.999;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0.;
    frame.span(kAtom_x)[1] = oh ? 0.96966 / std::numbers::sqrt2 : 2. * 1.2075 / 7.;
    frame.span(kAtom_y)[1] = oh ? 0.96966 / std::numbers::sqrt2 : -3. * 1.2075 / 7.;
    frame.span(kAtom_z)[1] = oh ? 0. : 6. * 1.2075 / 7.;
    ks.set_init_guess(cpu::scf::InitGuess::MINAO);
    ks.set_grid(cpu::scf::GridLevel::Fine);
    ks.set_convergence(1e-11, 1e-9);
    if (oh)
        ks.set_level_shift(0.2);
}
} // namespace

// PySCF 2.15.1 UKS, neutral Cartesian STO-3G, MINAO, LDA_X,LDA_C_VWN.
// Level 3 Treutler, original Becke with Treutler radii, NWChem pruning,
// small_rho_cutoff=0, conv_tol=1e-11 and conv_tol_grad=1e-10.
// e_tot [Ha], spin_square()[0] and two row-major 6x6 matrices (OH, O2) [Ha/Bohr²].
// Raw columns from grad.uks with grid_response=True at ±0.001 Bohr, differenced
// over 0.002 Bohr and seeded with the central density. OH retains the in-plane
// occupied beta pi orbital via a 0.2 Ha virtual shift and subspace canonicalization.
// Halving the step changed each entry by <6e-7. Minimum occupied overlap >0.99.
TEST(Hessian, RunMatchesMovingGridUksLsdaGradients)
{
    using namespace cpu::scf;
    const auto matrices = atv_test::Reference::load<std::array<std::array<double, 36>, 2>>("uks_lsda_hessian");
    const auto check = [](int z, int na, int nb, double energy, double spin_square, const auto& expected) {
        SCOPED_TRACE(z);
        cpu::Frame frame(2);
        UKS ks{BasisSet::STO3G, na, nb, cpu::xc::XCType::LSDA};
        prepare_uks_dimer(frame, ks, z);
        ks.set_max_iter(300);
        const auto result = Hessian{ks}.run(frame);
        ASSERT_TRUE(ks.converged());
        EXPECT_NEAR(ks.energy(), energy, 1e-8);
        const double spin = 0.5 * (na - nb);
        EXPECT_NEAR(spin * (spin + 1) + ks.determinant().spin_contamination(), spin_square, 1e-7);
        const auto& h = result.hessian;
        ASSERT_EQ(h.shape()[0], 6u);
        ASSERT_EQ(h.shape()[1], 6u);
        for (int i = 0; i < 6; ++i)
        {
            for (int j = 0; j < 6; ++j)
            {
                EXPECT_NEAR(h(i, j) * to_atomic_curvature, expected[6 * i + j], 2e-5) << i << ", " << j;
                EXPECT_EQ(h(i, j), h(j, i));
            }
            for (int j = 0; j < 3; ++j)
                EXPECT_NEAR((h(i, j) + h(i, j + 3)) * to_atomic_curvature, 0., 1e-9);
        }
    };
    check(1, 5, 4, -74.07389697844809, 0.7509516526914095, matrices[0]);
    check(8, 9, 7, -147.19381073495967, 2.0002018408523004, matrices[1]);
}

TEST(Hessian, RunMatchesFixedGridUksLsdaWithDenseAndMatrixFreeResponse)
{
    using namespace cpu::scf;
    // PySCF 2.15.1 UKS Hessian.kernel(), grid_response=False, same O2 input as above.
    // Row for the first oxygen's z coordinate, atom-major xyz order [Ha/Bohr²].
    constexpr double expected[] = {0.34164770351,  -0.51196422495, 0.95300803227,
                                   -0.34120708207, 0.51181163952,  -0.95225400123};
    for (bool matrix_free : {false, true})
    {
        SCOPED_TRACE(matrix_free);
        cpu::Frame frame(2);
        UKS ks{BasisSet::STO3G, 9, 7, cpu::xc::XCType::LSDA};
        prepare_uks_dimer(frame, ks, 8);
        ks.set_max_iter(200);
        if (matrix_free)
            ks.set_max_memory_mb(0);
        const auto result = Hessian{ks, false}.run(frame);
        ASSERT_TRUE(ks.converged());
        for (int j = 0; j < 6; ++j)
            EXPECT_NEAR(result.hessian(2, j) * to_atomic_curvature, expected[j], 2e-5) << j;
    }
}

#endif // ATV_HAS_HF
