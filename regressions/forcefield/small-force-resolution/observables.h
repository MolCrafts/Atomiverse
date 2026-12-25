#pragma once

#include <cstdio>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"

namespace {
void print_observables(const ATV::cpu::Frame& frame, const char* name,
                       const char* units) {
    using namespace ATV;
    std::vector<int> rows(frame.nlocal(), -1);
    for (int i = 0; i < frame.nlocal(); ++i)
        rows.at(frame.span(kAtom_tag)[i]) = i;
    std::printf(
        R"({"id":"%s","units":"%s","energy":%.17g,"edihed":%.17g,"eimp":%.17g,"forces":[)",
        name, units, frame.meta.get(kEnergy), frame.meta.get(kEnergyDihedral),
        frame.meta.get(kEnergyImproper));
    for (int i : rows) {
        if (i < 0)
            throw std::runtime_error("Missing owned tag");
        std::printf("%s[%.17g,%.17g,%.17g]", i == rows.front() ? "" : ",",
                    frame.span(kAtom_fx)[i], frame.span(kAtom_fy)[i],
                    frame.span(kAtom_fz)[i]);
    }
    std::printf("],\"virial\":[");
    for (int i = 0; i < 6; ++i)
        std::printf("%s%.17g", i ? "," : "", frame.meta.get(kStress)[i]);
    std::puts("]}");
}
} // namespace
