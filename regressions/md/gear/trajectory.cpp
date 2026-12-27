// Public MD trajectories and independent Evaluate snapshots, in atom tag order.
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef GEAR_CUDA
#include "atomiverse/cuda/component/observer.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/dynamics/fix_efield.cuh"
#include "atomiverse/cuda/dynamics/gear_pc.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_born.cuh"
namespace backend = ATV::cuda;
using List = ATV::cuda::NeighborList;
#else
#include "atomiverse/cpu/component/observer.h"
#include "atomiverse/cpu/dynamics/fix_efield.h"
#include "atomiverse/cpu/dynamics/gear_pc.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_born.h"
namespace backend = ATV::cpu;
using List = ATV::cpu::md::NeighborList<>;
#endif
using namespace ATV;

namespace {
using backend::md::GearPC;
using cpu::md::ConfigurationalThermostat;
using cpu::md::GaussKind;
using cpu::md::GaussThermostat;
constexpr double h = 0.001;

struct State {
    double x, y, z, vx, vy, vz;
};

void read_states(const cpu::Frame& f, State (&values)[8]) {
    const auto tags = f.span(kAtom_tag);
    const auto image = f.span(kAtom_image);
    const auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
    const auto vx = f.span(kAtom_vx), vy = f.span(kAtom_vy),
               vz = f.span(kAtom_vz);
    for (int i = 0; i < f.nlocal(); ++i)
        values[tags[i]] = {x[i] + 9. * image(i, 0),
                           y[i] + 9. * image(i, 1),
                           z[i] + 9. * image(i, 2),
                           vx[i],
                           vy[i],
                           vz[i]};
}

#ifdef GEAR_CUDA
__global__ void capture(backend::Frame::Atoms a, int n, State* out) {
    int i = threadIdx.x;
    if (i < n)
        out[a.tag[i]] = {a.x[i] + 9. * a.image[3 * i],
                         a.y[i] + 9. * a.image[3 * i + 1],
                         a.z[i] + 9. * a.image[3 * i + 2],
                         a.vx[i],
                         a.vy[i],
                         a.vz[i]};
}
#endif

// The fixtures have at most eight atoms with dense zero-based tags.
struct Predictor : backend::Observer {
    State values[8]{};
    std::string name() const override { return "gear_snapshot"; }
#ifdef GEAR_CUDA
    State* data = nullptr;
    bool graph_capturable() const override { return true; }
    backend::EvaluationDemand demand() const override {
        return {true, true, 1};
    }
    void build(const backend::BuildContext&) override {
        ATV_CUDA_CHECK(backend::device_malloc(&data, sizeof(values)));
    }
    void launch(const backend::LaunchContext& ctx) override {
        capture<<<1, 8, 0, static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            ctx.frame.atoms, ctx.frame.n_local(), data);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    void on_retrieve(const backend::BuildContext& ctx) override {
        ATV_CUDA_CHECK(cudaMemcpy(values, data,
                                  ctx.frame.n_local() * sizeof(State),
                                  cudaMemcpyDeviceToHost));
    }
    void destroy(const backend::DestroyContext&) override {
        cudaFree(data);
        data = nullptr;
    }
#else
    void launch(const backend::LaunchContext& ctx) override {
        read_states(ctx.frame, values);
    }
#endif
};

void emit(const cpu::Frame& f, const GearPC& gear, const std::string& name,
          int step, const char* phase, const Predictor* predicted = nullptr) {
    std::vector<int> rows(f.nlocal(), -1);
    for (int i = 0; i < f.nlocal(); ++i)
        rows.at(f.span(kAtom_tag)[i]) = i;
    std::cout << "{\"case\":\"" << name << "\",\"step\":" << step
              << ",\"phase\":\"" << phase << "\",\"atoms\":[";
    State states[8];
    read_states(f, states);
    for (int tag = 0; tag < f.nlocal(); ++tag) {
        const int i = rows[tag];
        if (i < 0)
            throw std::runtime_error("missing tag");
        if (tag)
            std::cout << ',';
        const auto& v = states[tag];
        std::cout << '[' << v.x << ',' << v.y << ',' << v.z << ',' << v.vx
                  << ',' << v.vy << ',' << v.vz << ',' << f.span(kAtom_fx)[i]
                  << ',' << f.span(kAtom_fy)[i] << ',' << f.span(kAtom_fz)[i]
                  << ']';
    }
    if (predicted) {
        std::cout << "],\"predictor\":[";
        for (int i = 0; i < f.nlocal(); ++i) {
            const auto& v = predicted->values[i];
            std::cout << (i ? "," : "") << "[" << v.x << "," << v.y << ","
                      << v.z << "," << v.vx << "," << v.vy << "," << v.vz
                      << "]";
        }
    }
    std::cout << "],\"energy\":" << f.meta.get(kEnergy) << ",\"virial\":[";
    for (int i = 0; i < 6; ++i)
        std::cout << (i ? "," : "") << f.meta.get(kStress)[i];
    std::cout << "],\"alpha\":" << gear.gauss_multiplier()
              << ",\"drift\":" << gear.constraint_drift()
              << ",\"xi\":" << gear.xi()
              << ",\"temperature\":" << gear.configurational_temperature()
              << "}\n";
}

void trajectory(const std::string& name, GearPC gear, bool single) {
    const bool eight = name == "eight";
    const bool field = name == "field";
    const int n = eight ? 8 : 4;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(9);
    const double xyz[][3] = {
        {2, 2, 2}, {3.12, 2.23, 2.13}, {2.31, 3.44, 2.52}, {2.74, 2.41, 3.53}};
    for (int i = 0; i < n; ++i) {
        int a = single ? i : n - 1 - i;
        f.span(kAtom_tag)[i] = a;
        f.span(kAtom_type)[i] = eight ? a : a % 2;
        f.span(kAtom_mass)[i] = 1 + a % 2;
        f.span(kAtom_charge)[i] = a % 2 ? -.7 : .8;
        f.span(kAtom_x)[i] = field && a == 0 ? 8.995
                             : name == "negative" && a == 1
                                 ? 2.64
                                 : xyz[a % 4][0] + 4 * (a / 4);
        f.span(kAtom_y)[i] = xyz[a % 4][1];
        f.span(kAtom_z)[i] = xyz[a % 4][2];
        f.span(kAtom_vx)[i] = name == "zero" ? 0 : .4 - .13 * a;
        f.span(kAtom_vy)[i] = name == "zero" ? 0 : .2 * (a % 3) - .09;
        f.span(kAtom_vz)[i] = name == "zero" ? 0 : .11 * (a % 2) + .03 * a;
    }
    Predictor observer;
    backend::md::MD md;
    backend::Evaluate eval;
    auto install = [&](auto& driver) {
        driver.set_units("lj");
        driver.enable_profiling(ProfileLevel::off);
        if (!field && !eight) {
#ifdef GEAR_CUDA
            driver.set_neighbor(List{3, .3});
#else
            driver.set_neighbor(List{3, .3, 1, 0, false}.set_atom_sort(1, .5));
#endif
            driver.set_evaluator(
                backend::PairBorn{{{0, 0, 2, .35, 1, .12, .01},
                                   {0, 1, 2.2, .34, 1, .15, .012},
                                   {1, 1, 1.8, .36, 1, .1, .009}},
                                  3}
                    .set_energy_shift(true));
        }
        if (name != "free")
            driver.set_evaluator(backend::md::FixEfield{.17, -.13, .09});
    };
    install(md);
    md.set_integrator_ref(gear);
    md.on(ATV::md::Phase::post_force).add_ref(observer, 900);
    md.build();
    if (single) {
        md.run(f, 40);
        emit(f, gear, name, 40, "single", &observer);
        return;
    }
    install(eval);
    eval.build();
    for (int step = 0; step <= 40; ++step) {
        if (step) {
            md.run(f, 1);
            emit(f, gear, name, step, "predicted", &observer);
        }
        if (step <= 6 || step == 40) {
            cpu::Frame copy(f);
            eval.run(copy);
            emit(copy, gear, name, step, "corrected");
        }
    }
}
} // namespace

int main() {
    std::cout << std::setprecision(17);
    for (bool single : {false, true}) {
        trajectory("field", GearPC{h}, single);
        trajectory("born", GearPC{h}, single);
        for (int axis = 0; axis < 3; ++axis) {
            for (auto [name, kind] : {std::pair{"kinetic", GaussKind::Kinetic},
                                      {"flow", GaussKind::Flow},
                                      {"transverse", GaussKind::Transverse}})
                trajectory(name + std::to_string(axis),
                           GearPC{h, GaussThermostat{kind, .04, axis}}, single);
        }
        trajectory("eight", GearPC{h, GaussThermostat{GaussKind::Flow, .04, 1}},
                   single);
        for (std::string name : {"config", "free", "negative", "hot"}) {
            ConfigurationalThermostat t{name == "hot" ? 4. : .04, 20};
            trajectory(name, GearPC{h, t}, single);
        }
    }
    try {
        trajectory("zero",
                   GearPC{h, GaussThermostat{GaussKind::Kinetic, .04, 0}},
                   true);
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()).find("kinetic energy is zero")
            != std::string::npos)
            return 0;
        throw;
    }
    throw std::runtime_error("accepted zero peculiar energy");
}
