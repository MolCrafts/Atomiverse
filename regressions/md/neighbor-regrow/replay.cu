/// Replay a deliberately small CUDA reserve against LAMMPS by tag.
#include "atomiverse/core/log.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/asynchronous/async_consumer.cuh"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"

namespace {

/// Records the labels of the frames it consumes.
class StepProbe : public ATV::cuda::AsyncObserver {
  public:
    std::string name() const override { return "step_probe"; }
    int frequency() const override { return 1; }
    ATV::CaptureColumns capture_columns() const override {
        ATV::CaptureColumns c;
        c.positions = true;
        return c;
    }
    std::mutex mtx;
    std::vector<ATV::BigInt> steps;

  protected:
    void consume(const ATV::cuda::CaptureView& v) override {
        const std::lock_guard<std::mutex> lock(mtx);
        steps.push_back(v.step);
    }
};

} // namespace

int main() {
    using namespace ATV;
    log_init({.console = false});
    report_logger().set_level(spdlog::level::off);
    std::cout << std::setprecision(17);
    int steps, reserve;
    while (std::cin >> steps >> reserve) {
        cpu::Frame f(64);
        for (int i = 0; i < 64; ++i) {
            f.span(kAtom_type)[i] = 0;
            f.span(kAtom_mass)[i] = 1;
            f.span(kAtom_tag)[i] = i + 1;
            for (auto key :
                 {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
                if (!(std::cin >> f.span(key)[i]))
                    throw std::invalid_argument("Missing atom");
        }
        f.box = cpu::Box::cubic(24);
        StepProbe probe;
        cuda::NeighborList neighbor{2.5, 0.3, reserve};
        cuda::md::MD sim;
        sim.set_units("lj");
        sim.set_neighbor_ref(neighbor);
        sim.set_evaluator(cuda::PairLJCut{1, 1, 2.5});
        sim.set_integrator(cuda::md::VelocityVerlet{0.01});
        sim.set_thermo(1, {"pe", "press"});
        sim.on(md::Phase::end_of_step).add_ref(probe, 20);
        sim.build();
        sim.run(f, 0);
        if (sim.run(f, steps) != steps)
            throw std::runtime_error("Wrong iteration count");
        std::vector<BigInt> labels;
        for (int i = 0; i <= steps; ++i)
            labels.push_back(i);
        if (probe.steps != labels)
            throw std::runtime_error("Missing or repeated capture");
        std::cout << neighbor.pairs().cluster_pair_capacity << ' '
                  << f.meta.get(kEnergy);
        for (int k = 0; k < 6; ++k)
            std::cout << ' ' << f.meta.get(kStress)[k];
        for (int i = 0; i < 64; ++i) {
            std::cout << ' ' << f.span(kAtom_tag)[i];
            for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy,
                             kAtom_vz, kAtom_fx, kAtom_fy, kAtom_fz})
                std::cout << ' ' << f.span(key)[i];
        }
        std::cout << std::endl;
    }
}
