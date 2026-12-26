// Standalone public MD replay. Feed the PRB93 records from constant_d_pins.py.
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#ifdef DFIELD_CUDA
#include "atomiverse/cuda/dynamics/fix_dfield.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/observe/classical_polarization.cuh"
namespace backend = ATV::cuda::md;
#else
#include "atomiverse/cpu/dynamics/fix_dfield.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/observe/classical_polarization.h"

namespace backend = ATV::cpu::md;
#endif

namespace {
using namespace ATV;

struct Pin {
    double total, energy, ez, pz;
    std::array<double, 3> polarization, dipole, force;
    int image[2][3];
};

bool replay(const std::string& style, const std::string& mode, int steps,
            bool split, const Pin& pin) {
    const double dt = style == "lj" ? .02 : style == "real" ? .2 : .0002;
    cpu::Frame f(3);
    f.box = cpu::Box::orthorhombic(10, 12, 14);
    constexpr double x[] = {9.7, .3, 5}, y[] = {.3, 11.7, 6},
                     z[] = {13.7, .3, 7};
    constexpr double drift[] = {.2, -.18, 0};
    constexpr int image[][3] = {{1, -1, 0}, {0, 0, 0}, {-3, 2, -1}};
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 1;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_charge)[i] = i == 0 ? 1 : i == 1 ? -1 : 0;
        f.span(kAtom_x)[i] = x[i];
        f.span(kAtom_y)[i] = y[i];
        f.span(kAtom_z)[i] = z[i];
        f.span(kAtom_vx)[i] = f.span(kAtom_vz)[i] = drift[i] / dt;
        f.span(kAtom_vy)[i] = -drift[i] / dt;
        for (int d = 0; d < 3; ++d)
            f.span(kAtom_image)(i, d) = image[i][d];
    }
    backend::FixDfield field(.125, -.25, mode == "zero" ? 0 : .375);
    field.polarization_feedback = mode != "vacuum";
    backend::FixDfield transverse(.0625, 0, 0);
    backend::ClassicalPolarization observer;
    backend::MD sim;
    sim.set_units(style);
#ifdef DFIELD_CUDA
    sim.set_neighbor(ATV::cuda::NeighborList{2., .1});
#else
    sim.set_neighbor(backend::NeighborList<>{2., .1, 1, 0, false});
#endif
    sim.set_integrator(backend::VelocityVerlet{dt});
    if (mode == "additive")
        sim.on(md::Phase::post_force).add_ref(transverse, 90);
    sim.on(md::Phase::post_force).add_ref(field, 100);
    sim.on(md::Phase::end_of_step).add_ref(observer, 50);
    sim.set_thermo(1, {"pe", "press"});
    sim.build();
    const int first = split ? 1 : steps;
    if (sim.run(f, first) != first)
        throw std::runtime_error("Incomplete run");
    if (split) {
        const backend::ClassicalPolarization fresh;
        observer = fresh;
        if (sim.run(f, steps - first) != steps - first)
            throw std::runtime_error("Incomplete continuation");
    }

    std::cout << style << ' ' << mode << ' ' << steps << ' ' << split;
    bool passed = true;
    auto compare = [&](const char* name, double actual, double ref) {
        if (!std::isfinite(actual) || !std::isfinite(ref)
            || std::abs(actual - ref)
                   > (ref == 0 ? 1e-12 : 1e-9 * std::abs(ref))) {
            std::cerr << style << ' ' << mode << ' ' << steps << ' ' << name
                      << " expected " << ref << " got " << actual << '\n';
            passed = false;
        }
    };
    auto check = [&](const char* name, double actual, double ref) {
        std::cout << ' ' << actual;
        compare(name, actual, ref);
    };
    const auto polarization = observer.P();
    const auto dipole = observer.dipole();
    for (int d = 0; d < 3; ++d)
        check("P", polarization[d], pin.polarization[d]);
    for (int d = 0; d < 3; ++d)
        check("dipole", dipole[d], pin.dipole[d]);
    check("Pz", field.last_Pz(), pin.pz);
    check("Ez", field.last_Ez(), pin.ez);
    check("energy", field.last_energy(), pin.energy);
    check("total", f.meta.get(kEnergy), pin.total);
    const auto* tags = f.span(kAtom_tag).data();
    for (int i = 0; i < 3; ++i) {
        const std::size_t row =
            std::find(tags, tags + f.nlocal(), i + 1) - tags;
        if (row == f.nlocal())
            throw std::runtime_error("Missing tag");
        const double force[] = {f.span(kAtom_fx)[row], f.span(kAtom_fy)[row],
                                f.span(kAtom_fz)[row]};
        for (int d = 0; d < 3; ++d) {
            check("force", force[d],
                  i == 2   ? 0
                  : i == 0 ? pin.force[d]
                           : -pin.force[d]);
            check("image", f.span(kAtom_image)(row, d),
                  i == 2 ? image[i][d] : pin.image[i][d]);
        }
    }
    for (int k = 0; k < 6; ++k)
        check("virial", f.meta.get(kStress)[k], 0);
    std::cout << '\n';
    if (style == "lj" && mode == "vacuum" && steps == 1) {
        // Continue from the vacuum velocities with a new first half kick.
        observer = backend::ClassicalPolarization{};
        field = backend::FixDfield(.125, -.25, .5);
        field.polarization_feedback = true;
        const double ez = .5 - 4 * std::numbers::pi * pin.pz;
        const double expected = pin.dipole[2] + drift[0] - drift[1]
                                + dt * dt * (2 * pin.force[2] + ez);
        if (sim.run(f, 1) != 1)
            throw std::runtime_error("Incomplete replacement run");
        compare("replacement dipole", observer.dipole()[2], expected);
    }
    return passed;
}
} // namespace

int main() {
    ATV::log_init({.console = false});
    ATV::report_logger().set_level(spdlog::level::off);
    std::cout << std::setprecision(17);
    bool passed = true;
    for (auto style : {"lj", "real", "metal"})
        for (auto mode : {"vacuum", "feedback", "zero", "additive"})
            for (int n : {1, 2, 7}) {
                std::string source, units, name;
                int step;
                Pin pin{};
                std::cin >> source >> units >> name >> step >> pin.total
                    >> pin.energy >> pin.ez >> pin.pz;
                for (auto* vec : {&pin.polarization, &pin.dipole, &pin.force})
                    for (double& v : *vec)
                        std::cin >> v;
                for (auto& atom : pin.image)
                    for (int& flag : atom)
                        std::cin >> flag;
                if (!std::cin || units != style || name != mode || step != n)
                    throw std::runtime_error("Missing or malformed pin");
                passed &= replay(style, mode, n, false, pin);
                if (n > 1)
                    passed &= replay(style, mode, n, true, pin);
            }
    return passed ? 0 : 1;
}
