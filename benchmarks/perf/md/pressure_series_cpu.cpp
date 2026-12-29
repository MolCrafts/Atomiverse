/// @brief Reduced pressure from a freshly initialized SLLOD liquid.
// atv_perf run --case md.pressure-series-cpu --size 36 --steps 100 --threads 1
// component::liquid(36), density 0.8. Shifted lj/cut 2.5, skin 0.3, xy erate
// 0.001, remap v, dt 0.002, T 1, damping 0.1, tchain 1. Add rate*y to vx
// for the reference. Write 14 columns every ten steps with 17 significant digits.
// AMD EPYC 9655, 46,656 atoms, best of five alternating warmed one-thread runs.
// Native 0.733005 s, Python MD.run(frame, 100) 0.790340 s, LAMMPS 2025.7.22.4.0
// run 100 post no with custom thermo 1.704980 s. All samples start from the same liquid.
#include "../components/host.h"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/dynamics/nvt_sllod.h"
#include "atomiverse/cpu/record/pressure_series_recorder.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <unistd.h>

namespace atv_perf
{
namespace
{
using namespace ATV;

ATV_PERF_CASE(
    s, {"md.pressure-series-cpu", Backend::cpu, Scope::warm_e2e, "SLLOD shear with lab-frame pressure output", {"lj"}})
{
    const BigInt steps = s.steps(100);
    const auto initial = component::liquid(s.size(36));
    cpu::Frame frame(initial);
    cpu::Frame restart(initial);
    std::string path = (std::filesystem::temp_directory_path() / "pressure-series.XXXXXX").string();
    const int fd = mkstemp(path.data());
    if (fd < 0)
        throw std::runtime_error("cannot create pressure series");
    close(fd);
    const ATV::detail::ScopeExit cleanup([&] {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    });
    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_neighbor(cpu::NeighborList<>{2.5, .3});
    sim.set_evaluator(cpu::PairLJCut{1, 1, 2.5});
    sim.set_integrator(cpu::md::NvtSllod{1, .1, .002, .001, 5, 1});
    sim.set_record(cpu::md::PressureSeries{path, 10, 1, 5});
    sim.build();
    Timer timer(s, sim, frame, steps);
    timer.set_reset([&] {
        // Force a fresh trajectory on the timed frame, including initial forces.
        sim.run(restart, 0);
        frame = initial;
    });
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    std::ifstream in(path);
    std::string header;
    while (in.peek() == '#')
        std::getline(in, header);
    BigInt step = 0;
    BigInt rows = 0;
    double strain = 0;
    double max_error = 0;
    while (in >> step >> strain)
    {
        if (step != rows * 10 || !std::isfinite(strain))
            throw std::runtime_error("invalid pressure series step or strain");
        max_error = std::max(max_error, std::abs(std::remainder(strain - 2e-6 * static_cast<double>(step), 1.)));
        for (int col = 0; col < 12; ++col)
        {
            double value = 0;
            if (!(in >> value) || !std::isfinite(value))
                throw std::runtime_error("invalid pressure or cell");
        }
        ++rows;
    }
    const BigInt expected_rows = 1 + steps / 10;
    s.check_invariant("rows", static_cast<double>(rows - expected_rows), 0, "count",
                      "Step zero and every tenth completed step");
    s.check_invariant("strain", max_error, 1e-12, "lj", "Cubic cell flips shift the shear strain by whole units");
}
} // namespace
} // namespace atv_perf
