/// Public MD replay of tools/lammps_oracle/inputs/move/in.linear.
#include <algorithm>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/dynamics/fix_move.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

namespace {
using namespace ATV;

void write_state(const cpu::Frame& f, std::string_view name, BigInt step) {
    std::cout << "{\"" << name << "/" << step << "\":[" << f.meta.get(kEnergy);
    const auto* tags = f.span(kAtom_tag).data();
    int rows[4];
    for (TagInt tag = 1; tag <= 4; ++tag) {
        const auto i = std::find(tags, tags + 4, tag) - tags;
        if (i == 4)
            throw std::runtime_error("Missing FixMove result tag");
        rows[tag - 1] = static_cast<int>(i);
    }
    auto triples = [&](auto x, auto y, auto z) {
        for (int i : rows)
            for (auto key : {x, y, z})
                std::cout << ',' << f.span(key)[i];
    };
    triples(kAtom_fx, kAtom_fy, kAtom_fz);
    triples(kAtom_x, kAtom_y, kAtom_z);
    for (int i : rows)
        for (int d = 0; d < 3; ++d)
            std::cout << ',' << f.span(kAtom_image)(i, d);
    triples(kAtom_vx, kAtom_vy, kAtom_vz);
    for (double w : f.meta.get(kStress))
        std::cout << ',' << w;
    std::cout << "]}\n";
}

template <class Driver, class Neighbor, class Pair, class Verlet, class Move>
void run(std::string_view name) {
    cpu::Frame f(4);
    f.box = cpu::Box::cubic(10);
    constexpr double initial[][6] = {{9.999, 3, 4, .01, .02, -.03},
                                     {2.2, 4, 4.5, .04, -.06, -.02},
                                     {1.1, 3.3, 4.2, -.02, .03, .01},
                                     {1.7, 2.3, 4.8, .05, -.02, .04}};
    for (int i = 0; i < 4; ++i) {
        int j = name == "reordered" ? 3 - i : i;
        f.span(kAtom_tag)[i] = j + 1;
        f.span(kAtom_type)[i] = j < 2 ? 0 : 1;
        f.span(kAtom_mass)[i] = j < 2 ? 2. : 1.5;
        int k = 0;
        for (auto key :
             {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
            f.span(key)[i] = initial[j][k++];
        f.span(kAtom_image)(i, 2) = j == 1 ? -1 : 0;
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, 4);
    constexpr double dt = .005;
    Move move{.4, -.2, .1, 0, dt};
    Driver sim;
    sim.set_units("lj");
    if (name == "permuted")
        sim.set_neighbor(Neighbor{3., .3, 1, 0, false}.set_atom_sort(1, 2.));
    else
        sim.set_neighbor(Neighbor{3., .3});
    sim.set_evaluator(Pair{.8, 1., 3.});
    sim.set_integrator(Verlet{dt});
    sim.on(md::Phase::initial_integrate).add_ref(move, +200);
    sim.on(md::Phase::post_force).add_ref(move, +150);
    sim.set_thermo(1, {"pe", "press"});
    sim.build();
    std::ptrdiff_t initial_row = -1;
    BigInt previous = 0;
    for (BigInt step : {0, 1, 3, 6, 10}) {
        if (name == "linear" && step != 10)
            continue;
        if (sim.run(f, step - previous) != step - previous)
            throw std::runtime_error("MD stopped early");
        write_state(f, name, step);
        previous = step;
        const auto* tags = f.span(kAtom_tag).data();
        const auto row = std::find(tags, tags + 4, 1) - tags;
        if (step == 0)
            initial_row = row;
        if (step == 3 && name == "permuted" && row == initial_row)
            throw std::runtime_error("Crossing atom did not change rows");
    }
    if (name == "split") {
        // A continuation must not assign an old origin to a replacement atom.
        auto* tags = f.span(kAtom_tag).data();
        *std::find(tags, tags + 4, 1) = 99;
        f.clear_tag_index();
        f.rebuild_tag_index(0, 4);
        try {
            sim.run(f, 1);
        } catch (const std::runtime_error& error) {
            if (std::string_view(error.what()).find("identity")
                != std::string_view::npos)
                return;
            throw;
        }
        throw std::runtime_error("MD accepted a replacement moving tag");
    }
}
} // namespace

int main() try {
    ATV::log_init({.console = false});
    ATV::report_logger().set_level(spdlog::level::off);
    std::cout << std::setprecision(17);
    for (auto name : {"linear", "split", "reordered", "permuted"})
        run<ATV::cpu::md::MD, ATV::cpu::md::NeighborList<>, ATV::cpu::PairLJCut,
            ATV::cpu::md::VelocityVerlet, ATV::cpu::md::FixMove>(name);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
