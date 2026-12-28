/// @file tests/cpu/scf/test_response.cpp
/// @brief Unit tests of cpu/scf/response.h: response methods refuse to analyse a
///        reference method that has not run.

#ifdef ATV_HAS_HF

#include <stdexcept>
#include <string_view>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/post_hf.h"
#include "atomiverse/cpu/scf/response.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/solvent.h"

using namespace ATV;

TEST(Polarizability, RunRejectsReferenceThatHasNotRun)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    EXPECT_THROW(static_cast<void>(cpu::scf::Polarizability<cpu::scf::RHF>{rhf}.run()), std::runtime_error);
}

TEST(Stability, RunRejectsReferenceThatHasNotRun)
{
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    using Stab = cpu::scf::Stability<cpu::scf::RHF>;
    EXPECT_THROW(static_cast<void>(Stab{rhf}.run()), std::runtime_error);
}

TEST(Hessian, RunRejectsDensityFittedRHFBeforeSCF)
{
    using namespace cpu::scf;
    cpu::Frame frame(1);
    RHF rhf{BasisSet::STO3G};
    for (auto fit : {RI::J, RI::JK})
    {
        rhf.ri = fit;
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
    rhf.ri = RI::JK;
    EXPECT_THROW(h.run(frame), std::invalid_argument);
    rhf.ri = RI::None;
    rhf.periodic = true;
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

#endif // ATV_HAS_HF
