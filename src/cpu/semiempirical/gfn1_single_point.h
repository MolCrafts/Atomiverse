#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include <algorithm>

namespace ATV::cpu::semiempirical::internal {
// Evaluate clears accumulators and can report SCC failure during retrieval.
// Publish only the requested outputs after the backend accepts the density.
template <class Evaluate>
void gfn1_single_point(Frame& frame, bool& with_forces, bool gradient,
                       Evaluate evaluate) {
    auto staged = frame;
    struct Restore {
        bool& setting;
        bool previous;
        ~Restore() { setting = previous; }
    } restore{with_forces, with_forces};
    with_forces = gradient;
    evaluate(staged);
    frame.meta.get(kEnergy) = staged.meta.get(kEnergy);
    frame.meta.get(kEnergyElectronic) = staged.meta.get(kEnergy);
    if (gradient)
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            std::copy_n(staged.span(key).data(), frame.nlocal(),
                        frame.span(key).data());
}
} // namespace ATV::cpu::semiempirical::internal
