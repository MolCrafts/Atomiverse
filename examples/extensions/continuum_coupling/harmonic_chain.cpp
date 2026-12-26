/// @file harmonic_chain.cpp
/// @brief Couple a harmonic chain to an external displacement at its right end.

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "atomiverse/core/log.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"

using namespace ATV;

int main() {
    log_init(LogConfig{.level = spdlog::level::warn});
    std::string magic, units;
    int version, components;
    if (!(std::cin >> magic >> version >> units >> components)
        || magic != "ATV-FEA-COUPLING" || version != 1 || units != "lj"
        || components != 1) {
        std::cerr << "Expected ATV-FEA-COUPLING 1 lj 1 handshake\n";
        return 1;
    }
    LocalInt count;
    BigInt steps;
    double dt;
    if (!(std::cin >> count >> steps >> dt) || count < 2 || steps < 1
        || !(dt > 0 && dt < 1)) {
        std::cerr << "Expected atom_count >= 2, steps >= 1 and 0 < dt < 1\n";
        return 1;
    }

    cpu::Frame frame(count);
    frame.box = cpu::Box::orthorhombic(count + 32.0, 16, 16);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, count);
    for (LocalInt i = 0; i < count; ++i) {
        double velocity;
        if (!(std::cin >> velocity) || !std::isfinite(velocity)) {
            std::cerr << "Missing or invalid initial velocity at " << i << '\n';
            return 1;
        }
        frame.span(kAtom_x)[i] = 16.0 + i;
        frame.span(kAtom_vx)[i] = velocity;
        frame.span(kAtom_mass)[i] = i == 0 ? 0.5 : 1.0;
        frame.span(kAtom_type)[i] = 0;
        if (i > 0)
            frame.add_bond(i - 1, i, 0);
    }

    cpu::md::MD sim;
    sim.set_units(units);
    // BondHarmonic uses K (r - r0)^2. Setting K = 1/2 gives unit stiffness.
    sim.set_evaluator(cpu::BondHarmonic{{0.5}, {1.0}});
    sim.set_integrator(cpu::md::VelocityVerlet{dt});
    sim.enable_profiling(ProfileLevel::off);
    sim.build();

    std::cout << std::setprecision(17);
    std::cout << "ATV-FEA-COUPLING-READY 1 lj 1\n" << std::flush;
    std::vector<LocalInt> row(count);
    for (BigInt step = 0;; ++step) {
        double face;
        if (!(std::cin >> face) || !std::isfinite(face)) {
            std::cerr << "Missing or invalid face displacement at " << step
                      << '\n';
            return 1;
        }
        for (LocalInt i = 0; i < count; ++i)
            row[frame.span(kAtom_tag)[i]] = i;
        const auto displacement = [&](TagInt tag) {
            return frame.span(kAtom_x)[row[tag]] - (16.0 + tag);
        };
        // Unit interface spring. The reported force acts on the partner.
        const double reaction = displacement(count - 1) - face;
        const double half_kick = -0.5 * dt * reaction; // terminal mass = 1
        const LocalInt end = row.back();
        if (step > 0)
            frame.span(kAtom_vx)[end] += half_kick;
        std::cout << step << ' ' << reaction;
        for (TagInt tag = 0; tag < count; ++tag) {
            std::cout << ' ' << displacement(tag) << ' '
                      << frame.span(kAtom_vx)[row[tag]];
        }
        std::cout << '\n' << std::flush;
        if (step == steps)
            break;

        // The two boundary half-kicks commute with the internal force kicks.
        frame.span(kAtom_vx)[end] += half_kick;
        sim.run(frame, 1);
    }
}
