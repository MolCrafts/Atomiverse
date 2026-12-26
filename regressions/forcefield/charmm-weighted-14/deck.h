// Shared nine-site input and tag-ordered observables for the CHARMM deck.
#pragma once
#include "atomiverse/cpu/frame/frame.h"
#include <cstdio>
#include <vector>

namespace charmm_deck {
inline void populate(ATV::cpu::Frame& frame, bool lj_only, bool isolated) {
    using namespace ATV;
    constexpr double xyz[][3] = {
        {23, 4, 4},       {0, 5, 4.25},         {1.25, 5.25, 5},
        {2.5, 4.5, 4.75}, {1.5, 3.25, 4.5},     {0, 3, 3.75},
        {10, 10, 10},     {11.25, 10.5, 10.25}, {2.25, 6, 5.5}};
    constexpr double charges[] = {.75,  -.25, .125, -.5, .375,
                                  -.75, .25,  -.25, .25};
    frame.box = cpu::Box::cubic(24);
    for (int i = 0; i < 9; ++i) {
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_type)[i] = i == 8 ? 2 : 1 + i % 2;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_charge)[i] = lj_only ? 0 : charges[i];
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    if (isolated)
        frame.span(kAtom_x)[7] = 15; // Separate the ordinary dimer.
    frame.rebuild_tag_index(0, 9);
    for (int i = 0; i < 6; ++i)
        frame.add_bond(i, (i + 1) % 6, 0);
    frame.add_bond(2, 8, 0);
    frame.build_special_list();
}

inline void print(const ATV::cpu::Frame& frame, const char* name,
                  const char* driver) {
    using namespace ATV;
    std::vector<int> order(9);
    for (int i = 0; i < 9; ++i)
        order.at(frame.span(kAtom_tag)[i]) = i;
    std::printf(R"({"case":"%s",)", name);
    if (driver)
        std::printf(R"("driver":"%s",)", driver);
    std::printf(R"("pe":%.17g,"pair":%.17g,"edihed":%.17g,"force":[)",
                frame.meta.get(kEnergy), frame.meta.get(kEnergyPair),
                frame.meta.get(kEnergyDihedral));
    for (int i : order)
        std::printf("%s%.17g,%.17g,%.17g", i == order.front() ? "" : ",",
                    frame.span(kAtom_fx)[i], frame.span(kAtom_fy)[i],
                    frame.span(kAtom_fz)[i]);
    std::printf("],\"virial\":[");
    for (int k = 0; k < 6; ++k)
        std::printf("%s%.17g", k ? "," : "", frame.meta.get(kStress)[k]);
    std::puts("]}");
}

} // namespace charmm_deck
