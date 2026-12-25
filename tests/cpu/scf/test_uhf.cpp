/// @file tests/cpu/scf/test_uhf.cpp
/// @brief Unit tests of `cpu::scf::UHF` (cpu/scf/uhf.h): what the
///        basis/occupation constructor stores and defaults (no SCF), and
///        the method name.

#ifdef ATV_HAS_HF

#include <gtest/gtest.h>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/uhf.h"

using ATV::cpu::scf::BasisSet;
using ATV::cpu::scf::UHF;

TEST(UHF, ConstructorStoresBasisOccupationChargeToleranceAndIterationCap) {
    const UHF uhf{BasisSet::STO3G, /*n_alpha=*/5, /*n_beta=*/4,
                  /*charge=*/1,    /*tol=*/1e-12, /*max_iter=*/50};
    EXPECT_EQ(uhf.basis, BasisSet::STO3G);
    EXPECT_EQ(uhf.n_alpha, 5);
    EXPECT_EQ(uhf.n_beta, 4);
    EXPECT_EQ(uhf.charge, 1);
    EXPECT_DOUBLE_EQ(uhf.tol, 1e-12);
    EXPECT_EQ(uhf.max_iter, 50);
}

TEST(UHF, ConstructorDefaultsChargeToleranceAndIterationCap) {
    const UHF uhf{BasisSet::STO3G, /*n_alpha=*/1, /*n_beta=*/0};
    EXPECT_EQ(uhf.n_alpha, 1);
    EXPECT_EQ(uhf.n_beta, 0);
    EXPECT_EQ(uhf.charge, 0);
    EXPECT_DOUBLE_EQ(uhf.tol, 1e-8);
    EXPECT_EQ(uhf.max_iter, 100);
}

TEST(UHF, NameIsUhf) {
    const UHF uhf{BasisSet::STO3G, /*n_alpha=*/5, /*n_beta=*/4,
                  /*charge=*/1,    /*tol=*/1e-12, /*max_iter=*/50};
    EXPECT_EQ(uhf.name(), "uhf");
}

TEST(UHF, DeltaScfRejectsInvalidPolicyAndRestoresPolicyOnGroundError) {
    using ATV::cpu::scf::MomStyle;
    ATV::cpu::Frame frame(1);
    UHF uhf{BasisSet::STO3G, 1, 0};
    uhf.mom = MomStyle::MOM;
    EXPECT_THROW(uhf.delta_scf(frame, 0, 1, MomStyle::Off),
                 std::invalid_argument);
    EXPECT_THROW(uhf.delta_scf(frame, 0, 1, static_cast<MomStyle>(99)),
                 std::invalid_argument);
    frame.span(ATV::kAtom_atomic_number)[0] = 2; // He requires two electrons.
    EXPECT_THROW(uhf.delta_scf(frame, 0, 1), std::invalid_argument);
    EXPECT_EQ(uhf.mom, MomStyle::MOM);
}

#endif
