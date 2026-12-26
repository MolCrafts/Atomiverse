#pragma once
// Standalone harmonic band observation through PathDriver::run.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "atomiverse/core/log.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/replica/replica_expansion.h"

namespace {
using namespace ATV;
using path::Phase;

constexpr std::array positions{kAtom_x, kAtom_y, kAtom_z};
constexpr std::array forces{kAtom_fx, kAtom_fy, kAtom_fz};
constexpr std::array velocities{kAtom_vx, kAtom_vy, kAtom_vz};
constexpr std::array<TagInt, 2> tags{41, 7};
constexpr std::array direction{1., 2., 2.};

void place(cpu::Frame& f, double q) {
    for (int a = 0; a < 3; ++a)
        f.span(positions[a])[1] = q * direction[a];
}

void print_state(const char* label, int image, const cpu::Frame& f) {
    std::printf("{\"case\":\"%s\",\"image\":%d,\"energy\":%.17g,\"virial\":[",
                label, image, f.meta.get(kEnergy));
    for (int a = 0; a < 6; ++a)
        std::printf("%s%.17g", a ? "," : "", f.meta.get(kStress)[a]);
    std::printf("],\"xyz\":[");
    for (int i = 0; i < 2; ++i)
        for (int a = 0; a < 3; ++a)
            std::printf("%s%.17g", i || a ? "," : "", f.span(positions[a])[i]);
    std::printf("],\"tags\":[%lld,%lld]",
                static_cast<long long>(f.span(kAtom_tag)[0]),
                static_cast<long long>(f.span(kAtom_tag)[1]));
}

struct Case {
    const char* label;
    int budget;
    bool relax = false;
    bool perturb = false;
};

void print_sample(const char* label, int image, const cpu::Frame& f,
                  long long step, double parameter, const double (&force)[6],
                  bool flag) {
    print_state(label, image, f);
    std::printf(",\"step\":%lld,\"parameter\":%.17g,\"force\":[", step,
                parameter);
    for (int k = 0; k < 6; ++k)
        std::printf("%s%.17g", k ? "," : "", force[k]);
    std::printf("],\"flag\":%s}\n", flag ? "true" : "false");
}

void report(const char* label, int iterations, const cpu::Frame& initial) {
    print_state(label, static_cast<int>(initial.meta.get(kStep)), initial);
    std::printf(",\"iterations\":%d}\n", iterations);
    for (int i = 0; i < 2; ++i)
        for (int a = 0; a < 3; ++a)
            if (initial.span(forces[a])[i] != 7
                || initial.span(velocities[a])[i] != 9)
                throw std::runtime_error(
                    "collapse overwrote force or velocity");
    if (initial.box.volume() != 32768 || initial.span(kAtom_num_bond)[0] != 1
        || initial.span(kAtom_bond_atom)(0, 0) != tags[1]
        || initial.span(kAtom_tag)[0] != tags[0]
        || initial.span(kAtom_tag)[1] != tags[1]
        || initial.span(kAtom_bond_type)(0, 0) != 0)
        throw std::runtime_error("collapse changed cell or bond");
}

template <class Observe>
void cases(Observe observe) {
    log_init({.console = false});
    cpu::Frame initial(2);
    initial.box = cpu::Box::cubic(32);
    initial.meta.get(kStep) = -1;
    for (int i = 0; i < 2; ++i) {
        initial.span(kAtom_tag)[i] = tags[i];
        initial.span(kAtom_type)[i] = 0;
        initial.span(kAtom_mass)[i] = 1;
        for (int a = 0; a < 3; ++a) {
            initial.span(positions[a])[i] = 0;
            initial.span(forces[a])[i] = 7;
            initial.span(velocities[a])[i] = 9;
        }
    }
    initial.clear_tag_index();
    initial.rebuild_tag_index(0, initial.nlocal());
    initial.add_bond(tags[0], tags[1], 0);
    place(initial, 0.5);
    auto product = initial;
    product.box = cpu::Box::cubic(64);
    for (auto key : positions)
        product.span(key)[0] = 0;
    place(product, 1.5);
    cpu::LinearInterpolation linear{product, 5};
    observe(Case{"tie", 1}, initial, linear);
    observe(Case{.label = "interior", .budget = 2, .perturb = true}, initial,
            linear);
    auto identical = initial;
    place(identical, 1.25);
    observe(Case{.label = "identity", .budget = 2, .perturb = true}, identical,
            cpu::IdentityReplication{{300, 350, 425, 550, 700}});
    observe(Case{.label = "relax", .budget = 6, .relax = true}, initial,
            linear);
    observe(Case{.label = "budget", .budget = 2, .relax = true}, initial,
            linear);
    observe(
        Case{.label = "backslide", .budget = 8, .relax = true, .perturb = true},
        initial, linear);
}

} // namespace
