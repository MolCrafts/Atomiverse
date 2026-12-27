// Standalone public CUDA Dimer replay. See REFERENCE.md for the exact surfaces.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/dimer.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/path/dimer.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace {
using namespace ATV;
namespace gpu = ATV::cuda;
enum class Surface { Signed, Coupled, Minimum, Anisotropic, Invalid };

// Each atom records its own midpoint and the three endpoint pairs of
// the first rotation. Recording stops before any subsequent iteration.
struct Sample {
    double r[3], force[3], energy;
};
struct Trace {
    int calls;
    Sample sample[8];
};

__global__ void evaluate(gpu::Frame f, int n, Surface surface, Trace* trace) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    auto a = f.atoms;
    double x = gpu::load_position(a.x, a.x_corr, i);
    double y = gpu::load_position(a.y, a.y_corr, i);
    double z = gpu::load_position(a.z, a.z_corr, i);
    double fx = -2 * x, fy = 2 * y, fz = -2 * z;
    if (surface == Surface::Coupled) {
        double projection = (gpu::load_position(a.x, a.x_corr, 0)
                             + 2 * gpu::load_position(a.x, a.x_corr, 1))
                            / 5;
        fx += 4 * (i + 1) * projection;
        fy = -2 * y;
    } else if (surface == Surface::Minimum)
        fy = -2 * y;
    else if (surface == Surface::Anisotropic)
        fz = -3 * z;
    double e = -.5 * (x * fx + y * fy + z * fz);
    int call = trace[i].calls++;
    if (call < 8)
        trace[i].sample[call] = {{x, y, z}, {fx, fy, fz}, e};
    gpu::store_force(a.fx, i, fx, f.force_fault);
    gpu::store_force(a.fy, i, fy, f.force_fault);
    gpu::store_force(a.fz, i, fz, f.force_fault);
    atomicAdd(&f.scalars->energy,
              surface == Surface::Invalid && call == 1 ? NAN : e);
    atomicAdd(&f.scalars->stress[0], x * fx);
}

class Quadratic final : public gpu::Potential {
    Surface surface;
    Trace* trace;

  public:
    Quadratic(Surface s, Trace* t) : surface(s), trace(t) {}
    std::string name() const override { return "saddle_quadratic"; }
    bool graph_capturable() const override { return true; }
    void launch(const gpu::LaunchContext& ctx) override {
        evaluate<<<(ctx.frame.n_atoms() + 255) / 256, 256, 0,
                   static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            ctx.frame, ctx.frame.n_atoms(), surface, trace);
    }
};

bool close(double value, double expected) {
    if (std::abs(value - expected)
        <= (expected == 0 ? 1e-12 : 1e-9 * std::abs(expected)))
        return true;
    std::printf("FAIL: %.17g expected %.17g\n", value, expected);
    return false;
}

bool translated(Trace* device, bool coupled) {
    int n = coupled ? 2 : 1;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(20);
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_mass)[i] = 1;
    }
    f.span(kAtom_x)[0] = .15;
    if (coupled)
        f.span(kAtom_x)[1] = .20;
    else
        f.span(kAtom_y)[0] = .20;
    gpu::path::Dimer d(.01, .03, 1, 1e-10, .02, 42);
    d.set_evaluator(
        Quadratic(coupled ? Surface::Coupled : Surface::Signed, device));
    Trace t[2]{};
    ATV_CUDA_CHECK(cudaMemset(device, 0, sizeof(t)));
    BigInt steps = d.run(f, 1);
    ATV_CUDA_CHECK(cudaMemcpy(t, device, sizeof(t), cudaMemcpyDeviceToHost));
    bool ok = steps == 1 && !d.converged() && close(d.max_force(), .44);
    using Vector = std::array<double, 6>;
    Vector mode{}, diff{}, force{};
    const double u = 1 / std::sqrt(5.);
    Vector target = coupled ? Vector{u, 0, 0, 2 * u} : Vector{0, 1};
    Vector initial = coupled ? Vector{.15, 0, 0, .20} : Vector{.15, .20};
    Vector physical = coupled ? Vector{.14, 0, 0, .48} : Vector{-.30, .40};
    double energy = 0;
    auto pos = std::array{f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z)};
    auto forces =
        std::array{f.span(kAtom_fx), f.span(kAtom_fy), f.span(kAtom_fz)};
    for (int i = 0; i < n; ++i) {
        ok &= t[i].calls == 8;
        const auto* s = t[i].sample;
        energy += s[0].energy;
        for (int k = 0; k < 3; ++k) {
            int j = 3 * i + k;
            mode[j] = (s[5].r[k] - s[6].r[k]) / .02;
            diff[j] = s[5].force[k] - s[6].force[k];
            force[j] = s[0].force[k];
            ok &= close(s[0].r[k], initial[j]) && close(force[j], physical[j])
                  && close(pos[k][i] - initial[j], -.12 * initial[j])
                  && close(forces[k][i], .88 * physical[j]);
        }
    }
    double dot = std::inner_product(mode.begin(), mode.end(), diff.begin(), 0.);
    double proj =
        std::inner_product(mode.begin(), mode.end(), force.begin(), 0.);
    double sign = std::copysign(1., mode[coupled ? 0 : 1]);
    double residual = 0;
    for (int j = 0; j < 3 * n; ++j) {
        residual = std::hypot(residual, diff[j] - dot * mode[j]);
        ok &= close(mode[j], sign * target[j])
              && close(force[j] - 2 * proj * mode[j], -2 * initial[j]);
    }
    std::printf("coupled=%d calls=%d E=%.17g C=%.17g p=%.17g norm=%.17g\n",
                coupled, t[0].calls, f.meta.get(kEnergy), -dot / .02, residual,
                d.max_force());
    ok &= close(-dot / .02, -2) && close(residual, 0)
          && close(energy, coupled ? -.0585 : -.0175)
          && close(f.meta.get(kEnergy), coupled ? -.0453024 : -.013552);
    // The restart assumes the translated midpoint passed every check.
    if (!ok)
        return false;
    if (coupled) {
        d.f_tol = 1e-10;
        BigInt restart = d.run(f, 300);
        std::printf("restart=%lld\n", static_cast<long long>(restart));
        ok &= restart == 9 && d.converged() && close(d.max_force(), 0)
              && close(f.meta.get(kEnergy), 0);
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < 3; ++k)
                ok &= close(pos[k][i], 0) && close(forces[k][i], 0);
    } else {
        d.f_tol = .45;
        ATV_CUDA_CHECK(cudaMemset(device, 0, sizeof(t)));
        ok &= d.run(f, INT_MAX) == 1 && d.converged()
              && close(f.meta.get(kEnergy), -.013552)
              && close(f.span(kAtom_fx)[0], -.264)
              && close(f.span(kAtom_fy)[0], .352)
              && close(f.meta.get(kStress)[0], .132 * -.264);
        ATV_CUDA_CHECK(
            cudaMemcpy(t, device, sizeof(t), cudaMemcpyDeviceToHost));
        ok &= t[0].calls == 7;
        std::printf("accepted calls=%d\n", t[0].calls);
    }
    return ok;
}

bool neighbor_rebuilds() {
    cpu::Frame ref(2);
    ref.box = cpu::Box::cubic(20);
    for (int i = 0; i < 2; ++i) {
        ref.span(kAtom_tag)[i] = 2 - i;
        ref.span(kAtom_mass)[i] = 1;
        ref.span(kAtom_type)[i] = 0;
        ref.span(kAtom_x)[i] = 4 + i * 1.2;
        ref.span(kAtom_y)[i] = 4 + i * .5;
        ref.span(kAtom_z)[i] = 4 + i * .3;
    }
    cpu::Frame gpu = ref;
    cpu::Evaluate eval;
    eval.set_neighbor(cpu::md::NeighborList<>{2.5, .01, 1, 0, true});
    eval.set_evaluator(cpu::PairLJCut{1, 1, 2.5});
    eval.build();
    cpu::path::Dimer cpu_search(.04, .03, 1, 1e-4, .01, 42);
    cpu_search.set_force_fn([&](cpu::Frame& f) { eval.run(f); });
    gpu::path::Dimer search(.04, .03, 1, 1e-4, .01, 42);
    search.set_neighbor(gpu::NeighborList{2.5, .01});
    search.set_evaluator(gpu::PairLJCut{1, 1, 2.5});
    bool ok = cpu_search.run(ref, 2) == 2;
    ok &= search.run(gpu, 2) == 2;
    ok &= search.converged() == cpu_search.converged();
    constexpr bool fp64 = gpu::kPrecisionMode == gpu::PrecisionMode::Double;
    auto compare = [&](double actual, double expected) {
        ok &= std::abs(actual - expected)
              <= (fp64 ? 1e-9 : 2e-4) * std::abs(expected);
    };
    compare(search.max_force(), cpu_search.max_force());
    compare(gpu.meta.get(kEnergy), ref.meta.get(kEnergy));
    for (int k = 0; k < 6; ++k)
        compare(gpu.meta.get(kStress)[k], ref.meta.get(kStress)[k]);
    for (int i = 0; i < 2; ++i) {
        ok &= gpu.span(kAtom_tag)[i] == ref.span(kAtom_tag)[i];
        for (auto key :
             {kAtom_x, kAtom_y, kAtom_z, kAtom_fx, kAtom_fy, kAtom_fz})
            compare(gpu.span(key)[i], ref.span(key)[i]);
    }
    std::printf("LJ neighbor rebuilds %s\n", ok ? "PASS" : "FAIL");
    return ok;
}
} // namespace

int main() {
    Trace* device;
    ATV_CUDA_CHECK(cudaMalloc(&device, 2 * sizeof(Trace)));
    bool ok = neighbor_rebuilds();
    ok &= translated(device, false);
    ok &= translated(device, true);
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_tag)[0] = 1;
    for (auto surface : {Surface::Minimum, Surface::Anisotropic,
                         Surface::Signed, Surface::Invalid}) {
        gpu::path::Dimer d(.01, .03, 1, 1e-10, .02, 42);
        ATV_CUDA_CHECK(cudaMemset(device, 0, 2 * sizeof(Trace)));
        d.set_evaluator(Quadratic(surface, device));
        const int budget = surface == Surface::Minimum   ? 19
                           : surface == Surface::Invalid ? INT_MAX
                                                         : 1;
        try {
            BigInt steps = d.run(f, budget);
            ok &= surface != Surface::Invalid && steps == budget
                  && d.converged() == (surface == Surface::Signed)
                  && close(d.max_force(), 0) && close(f.meta.get(kEnergy), 0);
        } catch (const std::domain_error&) {
            if (surface != Surface::Invalid)
                throw;
        }
        Trace t{};
        ATV_CUDA_CHECK(
            cudaMemcpy(&t, device, sizeof(t), cudaMemcpyDeviceToHost));
        std::printf("surface=%d calls=%d\n", int(surface), t.calls);
        if (surface == Surface::Minimum)
            ok &= t.calls == 1 + 2 * budget;
        if (surface == Surface::Invalid)
            ok &= t.calls == 3;
    }
    ATV_CUDA_CHECK(cudaFree(device));
    f.span(kAtom_x)[0] = .35;
    f.span(kAtom_y)[0] = .25;
    gpu::path::Dimer planar(.01, .03, 12, .001, .02, 42);
    planar.use_inverted_harmonic();
    BigInt steps = planar.run(f, 300);
    double r = std::hypot(f.span(kAtom_x)[0], f.span(kAtom_y)[0]);
    ok &= steps == 16 && planar.converged() && r < .1
          && planar.max_force() < .02 && close(planar.max_force(), r);
    std::printf("planar=%lld r=%.17g %s\n", static_cast<long long>(steps), r,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
