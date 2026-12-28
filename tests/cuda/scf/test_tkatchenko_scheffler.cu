#include "atomiverse/cuda/scf/tkatchenko_scheffler.cuh"
#include <gtest/gtest.h>
using namespace ATV::cuda::scf;
using ATV::cpu::scf::BasisSet;
TEST(TkatchenkoScheffler, ConstructorRejectsInvalidDamping) {
    RHF hf(BasisSet::STO3G);
    EXPECT_THROW(TkatchenkoScheffler(hf, 0, 20), std::invalid_argument);
    EXPECT_THROW(TkatchenkoScheffler(hf, 1, NAN), std::invalid_argument);
}
TEST(TkatchenkoScheffler, RunRejectsPeriodicAndUnknownAtoms) {
    RHF hf(BasisSet::STO3G);
    TkatchenkoScheffler ts(hf, .94, 20);
    ATV::cpu::Frame f(1);
    f.span(ATV::kAtom_atomic_number)[0] = 7;
    EXPECT_THROW(ts.calc_forces(f), std::invalid_argument);
    f.span(ATV::kAtom_atomic_number)[0] = 6;
    f.box = ATV::cpu::Box::cubic(10);
    EXPECT_THROW(ts.calc_forces(f), std::invalid_argument);
}
