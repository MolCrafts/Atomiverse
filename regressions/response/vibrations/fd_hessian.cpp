// Standalone public driver client for check_fd_hessian.py.
#include <array>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#ifdef __CUDACC__
#include "atomiverse/cuda/component/observer.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/longrange/ewald.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/coul_long.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "atomiverse/cuda/vibration/hessian.cuh"
#else
#include "atomiverse/cpu/component/observer.h"
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/coul_long.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/vibration/hessian.h"
#endif
using namespace ATV;

namespace {
#ifdef __CUDACC__
__global__ void sample(ATV::cuda::Frame::Atoms a, const SystemScalars* scalars,
                       int n, double* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        out[0] = scalars->energy;
        for (int j = 0; j < 6; ++j)
            out[1 + 3 * n + j] = scalars->stress[j];
    }
    if (i < n) {
        out[1 + 3 * i] = ATV::cuda::decode_force<double>(a.fx[i]);
        out[2 + 3 * i] = ATV::cuda::decode_force<double>(a.fy[i]);
        out[3 + 3 * i] = ATV::cuda::decode_force<double>(a.fz[i]);
    }
}

namespace engine = ATV::cuda;
#else
namespace engine = ATV::cpu;
#endif

class Samples : public engine::Observer {
  public:
    explicit Samples(int n) : values((6 * n + 1) * (3 * n + 7)) {}
    std::string name() const override { return "force_samples"; }
    std::vector<double> values;

#ifdef __CUDACC__
    bool graph_capturable() const override { return true; }
    void build(const ATV::cuda::BuildContext&) override {
        ATV_CUDA_CHECK(
            ATV::cuda::device_malloc(&data, values.size() * sizeof(double)));
    }
    void launch(const ATV::cuda::LaunchContext& ctx) override {
        int n = ctx.frame.n_atoms();
        sample<<<ATV::cuda::grid_size(n), ATV::cuda::kDefaultBlock, 0,
                 static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            ctx.frame.atoms, ctx.frame.scalars, n,
            data + ctx.step * (3 * n + 7));
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    void on_retrieve(const ATV::cuda::BuildContext&) override {
        ATV_CUDA_CHECK(cudaMemcpy(values.data(), data,
                                  values.size() * sizeof(double),
                                  cudaMemcpyDeviceToHost));
    }
    void destroy(const ATV::cuda::DestroyContext&) override { cudaFree(data); }
    double* data = nullptr;
#else
    void launch(const cpu::LaunchContext& ctx) override {
        auto& f = ctx.frame;
        auto offset = ctx.step * (3 * f.nlocal() + 7);
        values[offset++] = f.meta.get(kEnergy);
        const auto fx = f.span(kAtom_fx), fy = f.span(kAtom_fy),
                   fz = f.span(kAtom_fz);
        for (int i = 0; i < f.nlocal(); ++i) {
            values[offset++] = fx[i];
            values[offset++] = fy[i];
            values[offset++] = fz[i];
        }
        for (double value : f.meta.get(kStress))
            values[offset++] = value;
    }
#endif
};
} // namespace

int main(int argc, char** argv) {
    const bool rrho = argc == 2 && std::string_view(argv[1]) == "--rrho";
    const bool general = argc == 2 && std::string_view(argv[1]) == "general";
    if (argc != 1 && !general && !rrho)
        throw std::invalid_argument("usage: fd_hessian [general|--rrho]");
    // Keep the numeric records separate from CUDA runtime diagnostics.
    log_init({.console = false});
    std::cin.exceptions(std::ios::failbit | std::ios::badbit);
    int n, b;
    double k, rest;
    std::cin >> n >> b >> k >> rest;
    double side = 50, cutoff = 0, skin = 0, epsilon = 0, sigma = 0, alpha = 0,
           angle_k = 0, theta = 0;
    if (general)
        std::cin >> side >> cutoff >> skin >> epsilon >> sigma >> alpha
            >> angle_k >> theta;
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(side);
    frame.meta.get(kEnergy) = 42;
    for (int i = 0; i < n; ++i) {
        int z;
        std::cin >> z >> frame.span(kAtom_x)[i] >> frame.span(kAtom_y)[i]
            >> frame.span(kAtom_z)[i];
        frame.span(kAtom_atomic_number)[i] = z;
        frame.span(kAtom_mass)[i] = 10; // projection must use Z
        frame.span(kAtom_tag)[i] = n - i;
        if (general)
            std::cin >> frame.span(kAtom_tag)[i] >> frame.span(kAtom_charge)[i];
        frame.span(kAtom_fx)[i] = 7;
        frame.span(kAtom_vz)[i] = i + 1;
    }
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, n);
    frame.ensure_bonded_storage();
    for (int edge = 0; edge < b; ++edge) {
        int i, j;
        std::cin >> i >> j;
        frame.add_bond(frame.span(kAtom_tag)[i], frame.span(kAtom_tag)[j], 0);
    }
    if (angle_k) {
        int i, j, l;
        std::cin >> i >> j >> l;
        auto tags = frame.span(kAtom_tag);
        frame.add_angle(tags[i], tags[j], tags[l], 0);
    }
    frame.build_special_list();
    const auto original = frame;
    Samples samples(n);
    double temperature = 298.15, pressure = 1.01325;
    int multiplicity = 1, symmetry = 1;
    if (rrho)
        std::cin >> temperature >> pressure >> multiplicity >> symmetry;
#ifdef __CUDACC__
    ATV::cuda::vib::Hessian driver(temperature, pressure, multiplicity,
                                   symmetry);
#else
    cpu::vib::Hessian driver(temperature, pressure, multiplicity, symmetry, "",
                             "");
#endif
    auto configure = [&](auto& target, auto phase) {
        auto forces = target.on(phase);
#ifndef __CUDACC__
        if constexpr (std::is_same_v<decltype(phase), vib::Phase>)
            forces.add(cpu::ZeroStress{}, -998);
#endif
        if (b || !general)
            forces.add(engine::BondHarmonic{{k / 2}, {rest}});
        if (angle_k)
            forces.add(engine::AngleHarmonic{{angle_k / 2}, {theta}});
        if (cutoff) {
#ifdef __CUDACC__
            target.set_neighbor(engine::NeighborList{cutoff, skin});
#else
            target.set_neighbor(
                engine::md::NeighborList<>{cutoff, skin}.set_atom_sort(
                    1, 0, std::is_same_v<decltype(phase), vib::Phase>));
#endif
        }
        if (epsilon)
            forces.add(engine::PairLJCut{epsilon, sigma, cutoff}
                           .set_energy_shift(false)
                           .set_special_bonds(0, 1, 1));
        if (alpha) {
            forces.add(engine::CoulLong{alpha, cutoff})
                .add(engine::KSpaceEwald{alpha, 1e-16});
        }
        return forces;
    };
    configure(driver, vib::Phase::force).add_ref(samples, 1);
    driver.build();
    auto result = driver.run(frame);
    for (int i = 0; i < n; ++i) {
        if (frame.span(kAtom_tag)[i] != original.span(kAtom_tag)[i]
            || frame.span(kAtom_fx)[i] != 7 || frame.span(kAtom_vz)[i] != i + 1
            || frame.meta.get(kEnergy) != 42 || frame.box.length(0) != side
            || frame.span(kAtom_mass)[i] != original.span(kAtom_mass)[i]
            || frame.span(kAtom_charge)[i] != original.span(kAtom_charge)[i]
            || frame.span(kAtom_atomic_number)[i]
                   != original.span(kAtom_atomic_number)[i]
            || frame.span(kAtom_num_angle)[i]
                   != original.span(kAtom_num_angle)[i]
            || frame.span(kAtom_x)[i] != original.span(kAtom_x)[i]
            || frame.span(kAtom_y)[i] != original.span(kAtom_y)[i]
            || frame.span(kAtom_z)[i] != original.span(kAtom_z)[i]
            || frame.span(kAtom_num_bond)[i]
                   != original.span(kAtom_num_bond)[i])
            throw std::runtime_error("input frame changed");
        for (int j = 0; j < 2 * original.span(kAtom_num_angle)[i]; ++j)
            if (frame.span(kAtom_angle_atom)(i, j)
                != original.span(kAtom_angle_atom)(i, j))
                throw std::runtime_error("angle changed");
        for (int j = 0; j < original.span(kAtom_num_bond)[i]; ++j)
            if (frame.span(kAtom_bond_atom)(i, j)
                != original.span(kAtom_bond_atom)(i, j))
                throw std::runtime_error("bond changed");
    }
    std::cout << std::setprecision(17) << result.is_linear << ' '
              << result.n_imaginary << ' ' << result.frequencies.size() << '\n';
    const auto print = [](const auto& values) {
        for (double x : values)
            std::cout << x << ' ';
        std::cout << '\n';
    };
    if (rrho) {
        const auto thermal = [](const cpu::vib::HessianResult& r) {
            return std::array{r.zpe,   r.u_tot, r.h_tot, r.s_elec, r.s_trans,
                              r.s_rot, r.s_vib, r.s_tot, r.g_tot,  r.g_thermal};
        };
        const auto& cached = driver.last_result();
        const auto matches_cache = [&](const cpu::vib::HessianResult& r) {
            return thermal(r) == thermal(cached)
                   && r.frequencies == cached.frequencies
                   && r.is_linear == cached.is_linear
                   && r.n_imaginary == cached.n_imaginary;
        };
        if (!matches_cache(result))
            throw std::runtime_error("last_result mismatch");
        auto changed = original;
        auto& species = changed.span(kAtom_atomic_number)[0];
        species = species == 7 ? 8 : 7;
        auto next = driver.run(changed);
        if (next.s_trans == result.s_trans || !matches_cache(next))
            throw std::runtime_error("last_result not replaced");
        print(result.frequencies);
        print(thermal(result));
        return 0;
    }
    print(samples.values);
    print(result.hessian);
    print(result.frequencies);
    print(result.normal_modes);
    if (general) {
        engine::Evaluate point;
        point.set_units("metal");
        configure(point, evaluate::Phase::evaluate);
        point.build();
        // Keep the same coordinate-major, positive-first order as Hessian.
        for (double step : {0.0005, 0.00025}) {
            for (int j = 0; j < 3 * n; ++j) {
                for (double delta : {step, -step}) {
                    auto displaced = original;
                    auto axis = j % 3 == 0   ? kAtom_x
                                : j % 3 == 1 ? kAtom_y
                                             : kAtom_z;
                    displaced.span(axis)[j / 3] += delta;
                    point.run(displaced);
                    std::cout << displaced.meta.get(kEnergy) << ' ';
                    for (int i = 0; i < n; ++i)
                        std::cout << displaced.span(kAtom_fx)[i] << ' '
                                  << displaced.span(kAtom_fy)[i] << ' '
                                  << displaced.span(kAtom_fz)[i] << ' ';
                }
            }
            std::cout << '\n';
        }
    }
}
