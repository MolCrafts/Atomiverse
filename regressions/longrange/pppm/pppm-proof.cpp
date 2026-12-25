// Single-rank PPPM replay. Input records and output fields are in REFERENCE.md.
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/log.h"
#ifdef __CUDACC__
#include "atomiverse/cuda/dynamics/deform.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/longrange/pme.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/coul_long.cuh"
namespace backend = ATV::cuda;
using List = backend::NeighborList;
#else
#include "atomiverse/cpu/dynamics/deform.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/longrange/pppm.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/coul_long.h"
namespace backend = ATV::cpu;
using List = backend::md::NeighborList<>;
#endif

using namespace ATV;

namespace {
void snapshot(const std::string& name, cpu::Frame& f,
              const backend::KSpacePPPM& solver, std::array<int, 3> mesh) {
    const double alpha = solver.long_range_contract().alpha;
    std::vector<int> rows(f.nlocal(), -1);
    for (int i = 0; i < f.nlocal(); ++i)
        rows.at(f.span(kAtom_tag)[i] - 1) = i;
    std::cout << "{\"name\":\"" << name << "\",\"alpha\":" << alpha
              << ",\"grid\":[" << mesh[0] << ',' << mesh[1] << ',' << mesh[2]
              << "],\"cell\":[";
    for (int j = 0; j < 9; ++j)
        std::cout << (j ? "," : "") << f.box.cell()(j / 3, j % 3);
    std::cout << "],\"atoms\":[";
    for (int i : rows) {
        if (i < 0)
            throw std::runtime_error("Missing tag");
        std::cout << (i == rows.front() ? "" : ",") << '[' << f.span(kAtom_x)[i]
                  << ',' << f.span(kAtom_y)[i] << ',' << f.span(kAtom_z)[i]
                  << ',' << f.span(kAtom_charge)[i] << ']';
    }
    std::cout << "],\"pe\":" << f.meta.get(kEnergy) << ",\"forces\":[";
    for (int i : rows)
        std::cout << (i == rows.front() ? "" : ",") << f.span(kAtom_fx)[i]
                  << ',' << f.span(kAtom_fy)[i] << ',' << f.span(kAtom_fz)[i];
    std::cout << "],\"virial\":[";
    for (int j = 0; j < 6; ++j)
        std::cout << (j ? "," : "") << f.meta.get(kStress)[j];
    std::cout << "]}" << std::endl;
}

void replay(const std::string& mode, const std::string& name) {
    longrange::PppmAccuracyRequest req;
    std::cin >> req.order >> req.accuracy >> req.cutoff >> req.alpha;
    for (int& n : req.mesh)
        std::cin >> n;
    Mat3 h;
    for (int j = 0; j < 9; ++j) {
        std::cin >> req.cell[j];
        h(j / 3, j % 3) = req.cell[j];
    }
    std::cin >> req.natoms;
    if (!std::cin || req.natoms <= 0)
        throw std::runtime_error("Invalid setup");
    cpu::Frame f(req.natoms);
    f.box.set_cell(h);
    for (int i = 0; i < f.nlocal(); ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_mass)[i] = 1;
        double q;
        if (!(std::cin >> f.span(kAtom_x)[i] >> f.span(kAtom_y)[i]
              >> f.span(kAtom_z)[i] >> q))
            throw std::runtime_error("Missing atom");
        f.span(kAtom_charge)[i] = q;
        req.qsqsum += q * q;
    }
    using Solver = backend::KSpacePPPM;
    auto solver =
        req.alpha && req.mesh[0]
            ? Solver(req.alpha, {req.mesh[0], req.mesh[1], req.mesh[2]},
                     req.order)
            : Solver::from_accuracy(req);
    const double alpha = solver.long_range_contract().alpha;
    auto configure = [&](auto& driver) {
        driver.set_units("lj");
        driver.set_neighbor(List{req.cutoff, .3});
        driver.set_evaluator(backend::CoulLong{alpha, req.cutoff});
        driver.set_evaluator_ref(solver);
    };
    if (mode == "eval") {
        backend::Evaluate eval;
        configure(eval);
        eval.build();
        eval.run(f);
        // Evaluate releases the mesh. The companion MD record owns the counts.
        snapshot(name, f, solver, {});
        return;
    }
    constexpr double dt = .001;
    backend::md::MD sim;
    configure(sim);
    sim.set_integrator(backend::md::VelocityVerlet{dt});
    sim.set_thermo(1, {"pe", "press"});
    if (mode == "live" || mode == "changing") {
        using Deform = backend::md::Deform;
        sim.on(md::Phase::initial_integrate)
            .add(Deform{Deform::Mode::erate, 1., dt}, 200);
    }
    auto advance = [&](BigInt steps) {
        if (sim.run(f, steps) != steps)
            throw std::runtime_error("Early stop");
    };
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    sim.build();
    advance(0);
    if (mode == "fixed" || mode == "changing") {
        auto setup = Clock::now() - start;
        advance(3);
        start = Clock::now();
        advance(20);
        const auto elapsed = Clock::now() - start;
        const auto [nx, ny, nz] = solver.mesh();
        std::cout << "{\"mode\":\"" << mode << "\",\"atoms\":" << req.natoms
                  << ",\"lx\":" << f.box.cell()(0, 0) << ",\"grid\":[" << nx
                  << ',' << ny << ',' << nz << "],\"setup_s\":"
                  << std::chrono::duration<double>(setup).count()
                  << ",\"steps\":20,\"elapsed_s\":"
                  << std::chrono::duration<double>(elapsed).count() << "}"
                  << std::endl;
        return;
    }
    snapshot(name, f, solver, solver.mesh());
    if (mode == "live") {
        int segment = 0;
        for (int steps : {1, 1, 0}) {
            advance(steps);
            snapshot(name + std::to_string(++segment), f, solver,
                     solver.mesh());
        }
    } else if (mode != "md")
        throw std::runtime_error("Unknown mode");
}
} // namespace

int main() {
    log_init({.console = false});
    report_logger().set_level(spdlog::level::off);
    std::cout << std::setprecision(17);
    std::string mode, name;
    while (std::cin >> mode) {
        if (!(std::cin >> name))
            throw std::runtime_error("Missing case name");
        replay(mode, name);
    }
}
