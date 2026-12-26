// Public MD client for the FCC temperature protocol in REFERENCE.md.
#include <cstdio>
#include <random>
#ifdef DPD_CUDA
#include "atomiverse/cuda/component/observer.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_dpd.cuh"
namespace backend = ATV::cuda;
using List = ATV::cuda::NeighborList;
#else
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_dpd.h"
namespace backend = ATV::cpu;
using List = ATV::cpu::md::NeighborList<>;
#endif

using namespace ATV;

struct Stats {
    double sum = 0, drift = 0;
    int n = 0;
};

#ifdef DPD_CUDA
__global__ void sample_temperature(const ATV::cuda::mixed_t* vx,
                                   const ATV::cuda::mixed_t* vy,
                                   const ATV::cuda::mixed_t* vz,
                                   const long long* step, Stats* stats) {
    using Moments = ::cuda::std::array<double, 4>;
    using Reduce = cub::BlockReduce<Moments, 256>;
    __shared__ Reduce::TempStorage storage;
    const int i = threadIdx.x;
    const double x = vx[i], y = vy[i], z = vz[i];
    const Moments local{x, y, z, x * x + y * y + z * z};
    const auto total =
        Reduce(storage).Reduce(local, ATV::cuda::SumComponents<double, 4>{});
    if (i == 0) {
        double vv = total[3];
        for (int k = 0; k < 3; ++k) {
            stats->drift = fmax(stats->drift, fabs(total[k]));
            vv -= total[k] * total[k] / 256;
        }
        if (*step >= 10000) {
            stats->sum += vv / 765;
            ++stats->n;
        }
    }
}
#endif

struct Measure : backend::Observer {
    Stats result;
    std::string name() const override { return "measure"; }
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::end_of_step, 40)};
    }
#ifdef DPD_CUDA
    Stats* device = nullptr;
    Measure() {
        ATV_CUDA_CHECK(cudaMalloc(&device, sizeof(Stats)));
        ATV_CUDA_CHECK(
            cudaMemcpy(device, &result, sizeof(Stats), cudaMemcpyHostToDevice));
    }
    ~Measure() override { cudaFree(device); }
    bool graph_capturable() const override { return true; }
    void launch(const backend::LaunchContext& ctx) override {
        const auto& a = ctx.frame.atoms;
        sample_temperature<<<1, 256, 0,
                             static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            a.vx, a.vy, a.vz, ctx.runtime.device_step, device);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
#else
    void launch(const cpu::LaunchContext& ctx) override {
        auto& f = ctx.frame;
        double vv = 0;
        for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz}) {
            double p = 0;
            auto v = f.span(key);
            for (int i = 0; i < 256; i++) {
                p += v[i];
                vv += v[i] * v[i];
            }
            result.drift = std::max(result.drift, std::abs(p));
            vv -= p * p / 256;
        }
        if (ctx.step >= 10000) {
            result.sum += vv / 765;
            result.n++;
        }
    }
#endif
};
int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    int rep = std::atoi(argv[1]);
    std::mt19937 gen(1289 + rep * 103);
    std::normal_distribution<double> normal;
    double side = std::cbrt(256. / 3);
    cpu::Frame f(256);
    f.box = cpu::Box::cubic(side);
    for (int i = 0; i < 256; i++) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_mass)[i] = 1;
        int j = i / 4;
        f.span(kAtom_x)[i] = (j % 4 + 0.5 * ((i & 1) != 0)) * side / 4;
        f.span(kAtom_y)[i] = (j / 4 % 4 + 0.5 * ((i & 2) != 0)) * side / 4;
        f.span(kAtom_z)[i] =
            (j / 16 + 0.5 * ((i % 4 == 1) || (i % 4 == 2))) * side / 4;
    }
    for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz}) {
        double p = 0;
        auto v = f.span(key);
        for (int i = 0; i < 256; i++) {
            v[i] = normal(gen);
            p += v[i];
        }
        for (int i = 0; i < 256; i++)
            v[i] -= p / 256;
    }
    Measure observer;
    backend::md::MD sim;
    sim.set_units("lj");
    sim.enable_profiling(ProfileLevel::off);
    sim.set_evaluator(backend::PairDpd(25, 4.5, 1, 1, 0.01, 25981 + 137 * rep));
    sim.set_neighbor(List{1, 0.3});
    sim.set_integrator(backend::md::VelocityVerlet{0.005});
    sim.set_observer_ref(observer);
    sim.build();
    sim.run(f, 50000);
    auto& stats = observer.result;
#ifdef DPD_CUDA
    ATV_CUDA_CHECK(cudaMemcpy(&stats, observer.device, sizeof(Stats),
                              cudaMemcpyDeviceToHost));
#endif
    if (stats.n != 40000)
        return 1;
    std::printf("[%d,%.17g,%.17g]\n", rep, stats.sum / stats.n, stats.drift);
}
