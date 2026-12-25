/// Public Verlet replay of the switched LAMMPS addforce and efield pins.
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/frame/frame.h"

#ifdef FORCE_EPOCH_CUDA
#include "atomiverse/cuda/dynamics/fix_addforce.cuh"
#include "atomiverse/cuda/dynamics/fix_efield.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
namespace backend = ATV::cuda;
using Neighbor = backend::NeighborList;
#else
#include "atomiverse/cpu/dynamics/fix_addforce.h"
#include "atomiverse/cpu/dynamics/fix_efield.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
namespace backend = ATV::cpu;
using Neighbor = backend::md::NeighborList<>;
#endif

namespace {
using namespace ATV;

void step(backend::md::MD& sim, cpu::Frame& f, std::string_view style,
          std::string_view phase) {
    if (sim.run(f, 1) != 1)
        throw std::runtime_error("Incomplete Verlet step");
    std::cout << R"({"case":")" << style << '/' << phase << R"(","pe":)"
              << f.meta.get(kEnergy);
    const auto tags = f.span(kAtom_tag);
    auto triples = [&](const char* name, auto value) {
        std::cout << ",\"" << name << "\":[";
        for (int tag = 1; tag <= 3; ++tag) {
            const auto row =
                std::find(tags.data(), tags.data() + f.nlocal(), tag)
                - tags.data();
            if (row == f.nlocal())
                throw std::runtime_error("Missing tag");
            for (int k = 0; k < 3; ++k)
                std::cout << (tag == 1 && k == 0 ? "" : ",") << value(row, k);
        }
        std::cout << ']';
    };
    triples("image",
            [&](int i, int k) { return int(f.span(kAtom_image)(i, k)); });
    auto columns = [&](const char* name, auto x, auto y, auto z) {
        triples(name, [&](int i, int k) {
            return k == 0 ? x[i] : k == 1 ? y[i] : z[i];
        });
    };
    columns("x", f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z));
    columns("v", f.span(kAtom_vx), f.span(kAtom_vy), f.span(kAtom_vz));
    columns("force", f.span(kAtom_fx), f.span(kAtom_fy), f.span(kAtom_fz));
    std::cout << R"(,"virial":[)";
    for (int k = 0; k < 6; ++k)
        std::cout << (k ? "," : "") << f.meta.get(kStress)[k];
    std::cout << "]}\n";
}

template <class Fix>
void replay(std::string_view style, Fix& fix, Fix& fresh, double& x,
            double& y) {
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(16);
    constexpr double positions[][3] = {{15.8125, 4, 5}, {2, 8, 7}, {6, 12, 9}};
    constexpr int images[][3] = {{2, -2, 1}, {-1, 1, -2}, {1, 0, -1}};
    constexpr double charges[] = {1, -.5, 0};
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 1 + i % 2;
        f.span(kAtom_mass)[i] = 1 + i % 2;
        f.span(kAtom_charge)[i] = charges[i];
        f.span(kAtom_x)[i] = positions[i][0];
        f.span(kAtom_y)[i] = positions[i][1];
        f.span(kAtom_z)[i] = positions[i][2];
        f.span(kAtom_vx)[i] = 1;
        f.span(kAtom_vy)[i] = -.5;
        f.span(kAtom_vz)[i] = .25;
        for (int k = 0; k < 3; ++k)
            f.span(kAtom_image)(i, k) = images[i][k];
    }
    auto configure = [](backend::md::MD& sim, Fix& bias) {
        sim.set_units("lj");
        sim.set_neighbor(Neighbor{3., .01});
        sim.set_evaluator(backend::PairLJCut{0., 1., 3.});
        sim.set_integrator(backend::md::VelocityVerlet{.125});
        sim.on(md::Phase::post_force).add_ref(bias, 100);
        sim.set_thermo(1, {"pe", "press"});
        sim.build();
    };
    backend::md::MD sim;
    configure(sim, fix);
    step(sim, f, style, "A");
    cpu::Frame boundary(f);
    x = -1;
    y = -2;
    step(sim, f, style, "B");
    step(sim, f, style, "repeat");
    x = 1;
    y = 2;
    step(sim, f, style, "return");
    if constexpr (requires { fix.type_id; }) {
        fix.type_id = 2;
        step(sim, f, style, "type");
    }
    backend::md::MD control;
    configure(control, fresh);
    step(control, boundary, style, "fresh");
}
} // namespace

int main() {
    ATV::log_init({.console = false});
    ATV::report_logger().set_level(spdlog::level::off);
    std::cout << std::setprecision(17);
    backend::md::FixAddForce pull{1, 2, 3, 1}, fresh_pull{-1, -2, 3, 1};
    replay("addforce", pull, fresh_pull, pull.Fx, pull.Fy);
    backend::md::FixEfield field{1, 2, 3}, fresh_field{-1, -2, 3};
    replay("efield", field, fresh_field, field.Ex, field.Ey);
}
