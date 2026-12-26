/// @file surface_3d.cpp
/// @brief Advance a bonded cluster in contact with a moving continuum.
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "coupling_interface.h"

#include <iomanip>
#include <iostream>
#include <string>

using namespace ATV;
using coupling::Vector;

namespace {
void require(bool ok) {
    if (!ok)
        throw std::invalid_argument("invalid 3D coupling record or state");
}

template <class T>
T read() {
    T value;
    require(bool(std::cin >> value));
    return value;
}

double scalar() {
    double v = read<double>();
    require(std::isfinite(v));
    return v;
}

void send(const Vector& v) {
    for (double c : v) {
        require(std::isfinite(c));
        std::cout << ' ' << c;
    }
}

void run() {
    require(read<std::string>() == "ATV-SOLID" && read<int>() == 1
            && read<std::string>() == "lj" && read<int>() == 3);
    const auto count = read<LocalInt>();
    const auto nodes = read<LocalInt>();
    const auto sites = read<LocalInt>();
    const auto bonds = read<LocalInt>();
    const auto steps = read<BigInt>();
    const double dt = scalar(), stiffness = scalar();
    require(count >= 2 && count <= 1000000 && nodes > 0 && nodes <= 1000000
            && sites > 0 && sites <= count && bonds > 0 && bonds <= 4000000
            && steps > 0 && dt > 0 && dt < 1 && stiffness > 0);

    cpu::Frame frame(count);
    frame.box = cpu::Box::cubic(64.);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, count);
    for (LocalInt i = 0; i < count; ++i) {
        for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
            const double x = scalar();
            require(std::abs(x) < 15.);
            frame.span(key)[i] = x + 32.;
        }
        for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
            frame.span(key)[i] = scalar();
        frame.span(kAtom_mass)[i] = scalar();
        require(frame.span(kAtom_mass)[i] > 0);
        frame.span(kAtom_type)[i] = 0;
    }
    for (LocalInt i = 0; i < bonds; ++i) {
        const auto a = read<TagInt>(), b = read<TagInt>();
        require(a >= 0 && a < count && b >= 0 && b < count && a != b);
        frame.add_bond(a, b, 0);
    }
    std::vector<coupling::Row> weights(sites);
    std::vector<TagInt> tags(sites);
    std::vector<bool> used(count);
    for (LocalInt i = 0; i < sites; ++i) {
        const auto tag = read<TagInt>();
        const auto size = read<LocalInt>();
        require(tag >= 0 && tag < count && !used[tag] && size > 0
                && size <= nodes);
        used[tag] = true;
        tags[i] = tag;
        for (LocalInt j = 0; j < size; ++j) {
            const auto node = read<LocalInt>();
            require(node >= 0 && node < nodes);
            weights[i].emplace_back(node, scalar());
        }
    }
    const coupling::Interface map(nodes, std::move(weights));
    cpu::md::MD md;
    md.set_units("lj");
    md.set_evaluator(cpu::BondHarmonic{{.5}, {1.}});
    md.set_integrator(cpu::md::VelocityVerlet{dt});
    md.enable_profiling(ProfileLevel::off);
    md.build();

    std::vector<LocalInt> row(count);
    std::vector<Vector> x(count), boundary(nodes), force(sites);
    std::cout << std::setprecision(17) << "ATV-SOLID-READY 1 lj 3\n"
              << std::flush;
    for (BigInt step = 0;; ++step) {
        require(read<BigInt>() == step);
        for (auto& p : boundary)
            for (double& c : p)
                c = scalar();
        const auto target = map.interpolate(boundary);
        for (LocalInt i = 0; i < count; ++i) {
            const auto tag = frame.span(kAtom_tag)[i];
            row[tag] = i;
            x[tag] = {frame.span(kAtom_x)[i] - 32.,
                      frame.span(kAtom_y)[i] - 32.,
                      frame.span(kAtom_z)[i] - 32.};
            for (double c : x[tag])
                require(std::abs(c) < 15.);
        }
        double energy = 0.;
        for (LocalInt i = 0; i < sites; ++i)
            for (int k = 0; k < 3; ++k) {
                const double gap = x[tags[i]][k] - target[i][k];
                force[i][k] = stiffness * gap;
                energy += .5 * force[i][k] * gap;
            }
        require(std::isfinite(energy));
        const auto kick = [&] {
            for (LocalInt i = 0; i < sites; ++i) {
                const auto r = row[tags[i]];
                const double scale = .5 * dt / frame.span(kAtom_mass)[r];
                int k = 0;
                for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
                    frame.span(key)[r] -= scale * force[i][k++];
            }
        };
        if (step)
            kick();
        std::cout << step << ' ' << energy;
        for (const auto& f : map.reactions(force))
            send(f);
        for (auto i : row) {
            send(x[frame.span(kAtom_tag)[i]]);
            send({frame.span(kAtom_vx)[i], frame.span(kAtom_vy)[i],
                  frame.span(kAtom_vz)[i]});
        }
        std::cout << '\n' << std::flush;
        if (step == steps)
            break;
        kick();
        md.run(frame, 1);
    }
}
} // namespace

int main() {
    log_init(LogConfig{.level = spdlog::level::warn});
    try {
        run();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
