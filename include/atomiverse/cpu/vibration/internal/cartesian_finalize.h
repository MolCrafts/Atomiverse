#pragma once

#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/vibration/internal/acoustic_sum_rule.h"
#include "atomiverse/cpu/vibration/mass_weighting.h"

namespace ATV::cpu::vib::internal
{
/// One pass over supplied Cartesian curvature in eV/Å², with no force plan.
template <class Diagonalizer>
class CartesianFinalize final : public Driver<ATV::vib::Phase>
{
  public:
    bool uses_electronic_frame() const override { return true; }
    bool requires_full_frame() const override { return true; }

    explicit CartesianFinalize(HessianWorkspace* ws, bool acoustic_sum_rule = false)
    {
        if (acoustic_sum_rule)
            this->on(ATV::vib::Phase::diagonalize).add(AcousticSumRule{ws}, -1);
        this->bind_defaults(MassWeighting{ws});
        this->bind_defaults(Diagonalizer{ws});
    }

    void run_finalize(cpu::Frame& frame, int n_atoms)
    {
        this->build();
        setup_pass(frame);
        step_once(BigInt{6} * n_atoms);
        teardown_pass();
    }

  protected:
    void validate_components() const override {}
};
} // namespace ATV::cpu::vib::internal
