/// @file tests/cpu/vibration/test_phonon.cpp
/// @brief Unit tests of `cpu::vib::Phonon` (cpu/vibration/phonon.h): build-time
///        wiring of a GPW force source without a NeighborList.
///
/// Full FD spectrum is the e2e regression `reg_gpw-fd-phonon-si` (6N SCF).

#include <gtest/gtest.h>

#include <utility>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gpw_evaluator.h"
#include "atomiverse/cpu/gpw/gth_potential.h"
#include "atomiverse/cpu/vibration/phonon.h"

using namespace ATV;
using namespace ATV::cpu::vib;

TEST(Phonon, BuildAcceptsGpwEvaluatorWithoutNeighborList)
{
    const cpu::gpw::Kind Si{molrs::Element::Si, cpu::gpw::GaussianBasis(molrs::Element::Si, "DZVP-MOLOPT-GTH"),
                            cpu::gpw::GthPotential(molrs::Element::Si, "GTH-PBE-q4")};
    cpu::gpw::GpwDft dft{{Si}, /*cutoff_ry=*/150.0, cpu::xc::XCType::PADE};
    dft.set_max_iter(20);
    dft.set_convergence(1e-6);
    dft.set_mixing(0.4);
    cpu::gpw::GPWEvaluator eval(std::move(dft), /*compute_forces=*/true);

    Phonon phonon(1, 1, 1);
    // No set_neighbor — GPW is not a NeighborConsumer.
    phonon.on(ATV::vib::Phase::force).add_ref(eval);
    EXPECT_NO_THROW(phonon.build());
}
