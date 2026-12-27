#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include <algorithm>

namespace ATV::cpu::semiempirical::internal {
// Evaluate clears accumulators and can report SCC failure during retrieval.
// Publish only the requested outputs after the backend accepts the density.
template <class Method>
void gfn1_single_point(Frame& frame, Method& method, bool gradient) {
    auto staged = frame;
    struct Restore {
        bool& setting;
        bool previous;
        ~Restore() { setting = previous; }
    } restore{method.with_forces, method.with_forces};
    method.with_forces = gradient;
    single_point(staged, method);
    frame.meta.get(kEnergy) = staged.meta.get(kEnergy);
    frame.meta.get(kEnergyElectronic) = staged.meta.get(kEnergy);
    if (gradient)
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            std::copy_n(staged.span(key).data(), frame.nlocal(),
                        frame.span(key).data());
}
} // namespace ATV::cpu::semiempirical::internal
