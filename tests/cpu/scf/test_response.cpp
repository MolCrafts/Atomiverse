/// @file tests/cpu/scf/test_response.cpp
/// @brief Unit tests of cpu/scf/response.h: `Stability` refuses to analyse a
///        reference method that has not run.

#ifdef ATV_HAS_HF

#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/post_hf.h"
#include "atomiverse/cpu/scf/response.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/solvent.h"

using namespace ATV;

TEST(Stability, RunRejectsReferenceThatHasNotRun) {
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    using Stab = cpu::scf::Stability<cpu::scf::RHF>;
    EXPECT_THROW(Stab{rhf}.run(), std::runtime_error);
}

TEST(Hessian, RunRejectsDensityFittedRHFBeforeSCF) {
    using namespace cpu::scf;
    cpu::Frame frame(1);
    RHF rhf{BasisSet::STO3G};
    for (auto fit : {RI::J, RI::JK}) {
        rhf.ri = fit;
        EXPECT_THROW(Hessian{rhf}.run(frame), std::runtime_error);
    }
}

TEST(Hessian, RunRejectsUnsupportedMP2ReferencesBeforeSCF) {
    using namespace cpu::scf;
    cpu::Frame frame(1);
    RHF rhf{BasisSet::STO3G};
    MP2 mp{rhf};
    Hessian h{mp};
    mp.frozen = 1;
    EXPECT_THROW(h.run(frame), std::invalid_argument);
    mp.frozen = 0;
    mp.ss_scale = 0;
    EXPECT_THROW(h.run(frame), std::invalid_argument);
    mp.ss_scale = 1;
    rhf.ri = RI::JK;
    EXPECT_THROW(h.run(frame), std::invalid_argument);
    rhf.ri = RI::None;
    rhf.periodic = true;
    EXPECT_THROW(h.run(frame), std::invalid_argument);

    WithSolvent<RHF> solvated{RHF{BasisSet::STO3G}, SolventModel::CPCM, 78.4};
    MP2 mp_pcm{solvated.mf};
    try {
        Hessian{mp_pcm}.run(frame);
        FAIL() << "Expected rejection before SCF";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(),
                     "MP2 Hessian does not support continuum solvation");
    }
}

#endif // ATV_HAS_HF
