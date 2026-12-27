/// @brief Fourier bending on two minimum-image legs.
/// Port of LAMMPS src/EXTRA-MOLECULE/angle_fourier.cpp and src/angle.cpp
/// (c7ae612a9497437412cb787b78769570f48653dd). Copyright (2003) Sandia Corporation. GNU GPL.
#include "atomiverse/core/internal/angle_fourier.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/energy_term.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/potentials/angle_fourier.cuh"

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ATV {
namespace cuda {

namespace {
struct FourierRow {
    force_t scale, c0, c1, c2;
};
} // namespace

struct AngleFourier::State {
    explicit State(const std::vector<ATV::internal::FourierRow>& validated) {
        rows.reserve(validated.size());
        for (const auto& p : validated)
            rows.push_back({force_t(p.scale), force_t(p.c0), force_t(p.c1),
                            force_t(p.c2)});
    }

    std::vector<FourierRow> rows;
    FourierRow* device = nullptr;
};

AngleFourier::AngleFourier(const std::vector<double>& K,
                           const std::vector<double>& C0,
                           const std::vector<double>& C1,
                           const std::vector<double>& C2)
    : state_(
          std::make_unique<State>(ATV::internal::fourier_rows(K, C0, C1, C2))) {
}

AngleFourier::AngleFourier(const std::vector<ATV::internal::FourierRow>& rows) {
    if (rows.empty())
        throw std::invalid_argument("AngleFourier: empty coefficient table");
    for (const auto& row : rows)
        row.validate();
    state_ = std::make_unique<State>(rows);
}

AngleFourier::~AngleFourier() = default;
AngleFourier::AngleFourier(AngleFourier&&) noexcept = default;
AngleFourier& AngleFourier::operator=(AngleFourier&&) noexcept = default;

namespace {

__global__ __launch_bounds__(ATV::cuda::kDefaultBlock, 4) void fourier_angle_k(
    const pos_t* __restrict__ x, const pos_t* __restrict__ y,
    const pos_t* __restrict__ z, fixed_t* __restrict__ fx,
    fixed_t* __restrict__ fy, fixed_t* __restrict__ fz, ForceFault* fault,
    EnergyTerm energy, acc_t* __restrict__ stress, const int* __restrict__ ai,
    const int* __restrict__ aj, const int* __restrict__ ak,
    const int* __restrict__ at, const FourierRow* __restrict__ rows,
    cuda::Box box_arg, int n_angles, const int* __restrict__ live) {
    const auto box = box_arg.current().as<force_t>();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Tail lanes contribute zero and still participate in the CUB collective.
    acc_t v = 0;
    acc_t my_v[6] = {};
    DeferredForceAdds<9> adds;

    if (idx < n_angles && idx < *live) {
        const int i = ai[idx], j = aj[idx], k = ak[idx];
        // LAMMPS delx1 = x[i1] - x[i2], delx2 = x[i3] - x[i2] (i2 = centre).
        force_t d1[3] = {x[i] - x[j], y[i] - y[j], z[i] - z[j]};
        force_t d2[3] = {x[k] - x[j], y[k] - y[j], z[k] - z[j]};
        box.min_image(d1[0], d1[1], d1[2]);
        box.min_image(d2[0], d2[1], d2[2]);

        const force_t aa = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2];
        const force_t bb = d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2];
        const force_t ab = sqrt(aa) * sqrt(bb);
        if (!(ab > 0) || !isfinite(ab)) {
            raise_force_fault(fault, ForceFault::kFourierAngle, j);
        } else {
            const auto p = rows[at[idx]];
            const force_t dot = d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2];
            const force_t c = fmin(force_t(1), fmax(force_t(-1), dot / ab));
            v = acc_t(p.scale * (p.c0 + p.c1 * c + p.c2 * (2 * c * c - 1)));
            // Differentiate in cos(theta) to keep straight and folded angles finite.
            const force_t g = p.scale * (p.c1 + 4 * p.c2 * c);
            const force_t a11 = g * c / aa, a22 = g * c / bb, a12 = -g / ab;
            force_t f1[3], f3[3];
#pragma unroll
            for (int d = 0; d < 3; ++d) {
                f1[d] = a11 * d1[d] + a12 * d2[d];
                f3[d] = a22 * d2[d] + a12 * d1[d];
            }
            adds.add(0, fx, i, f1[0], fault);
            adds.add(1, fy, i, f1[1], fault);
            adds.add(2, fz, i, f1[2], fault);
            adds.add(3, fx, k, f3[0], fault);
            adds.add(4, fy, k, f3[1], fault);
            adds.add(5, fz, k, f3[2], fault);
            adds.add(6, fx, j, -(f1[0] + f3[0]), fault);
            adds.add(7, fy, j, -(f1[1] + f3[1]), fault);
            adds.add(8, fz, j, -(f1[2] + f3[2]), fault);

            // LAMMPS ev_tally: v_ab = d1_a F1_b + d2_a F3_b, Voigt xx yy zz xy xz yz.
            my_v[0] = acc_t(d1[0] * f1[0] + d2[0] * f3[0]);
            my_v[1] = acc_t(d1[1] * f1[1] + d2[1] * f3[1]);
            my_v[2] = acc_t(d1[2] * f1[2] + d2[2] * f3[2]);
            my_v[3] = acc_t(d1[0] * f1[1] + d2[0] * f3[1]);
            my_v[4] = acc_t(d1[0] * f1[2] + d2[0] * f3[2]);
            my_v[5] = acc_t(d1[1] * f1[2] + d2[1] * f3[2]);
        }
    }
    ::cuda::std::array<acc_t, 7> my_vals = {v,       my_v[0], my_v[1], my_v[2],
                                            my_v[3], my_v[4], my_v[5]};
    // Null energy/stress: the step has no eflag/vflag (LAMMPS ev_set). The
    // pointers are uniform, so skipping the collective is safe.
    if (energy || stress != nullptr) {
        using Reduce =
            cub::BlockReduce<::cuda::std::array<acc_t, 7>, kDefaultBlock>;
        __shared__ typename Reduce::TempStorage reduction;
        const auto out =
            Reduce(reduction).Reduce(my_vals, SumComponents<acc_t, 7>{});
        if (threadIdx.x == 0) {
            if (energy)
                energy.add(out[0]);
            if (stress != nullptr) {
#pragma unroll
                for (int c = 0; c < 6; ++c)
                    atomicAdd(&stress[c], out[c + 1]);
            }
        }
    }
    adds.check(fault);
}

} // anonymous namespace

void AngleFourier::build(const BuildContext& ctx) {
    const int nt = static_cast<int>(state_->rows.size());

    // Build-time type check (a launch never branches on host data). The
    // default `supports_input_changes` rejects identity edits, so the angle
    // list cannot change under a built component.
    const int na = ctx.frame.n_angles();
    if (na > 0) {
        std::vector<int> types(static_cast<std::size_t>(na));
        ATV_CUDA_CHECK(cudaMemcpy(types.data(), ctx.frame.angles.type,
                                  types.size() * sizeof(int),
                                  cudaMemcpyDeviceToHost));
        for (int t : types)
            if (t < 0 || t >= nt)
                throw std::invalid_argument(
                    "AngleFourier: angle type " + std::to_string(t)
                    + " outside the coefficient table of "
                    + std::to_string(nt));
    }

    const auto bytes = state_->rows.size() * sizeof(FourierRow);
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&state_->device, bytes));
    ATV_CUDA_CHECK(cudaMemcpy(state_->device, state_->rows.data(), bytes,
                              cudaMemcpyHostToDevice));
}

void AngleFourier::launch(const LaunchContext& ctx) {
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& f = ctx.frame;
    const int na = f.n_angles();
    if (na == 0)
        return;
    const int block = kDefaultBlock;
    const int grid = grid_size(na);
    fourier_angle_k<<<grid, block, 0, stream>>>(
        f.atoms.x, f.atoms.y, f.atoms.z, f.atoms.fx, f.atoms.fy, f.atoms.fz,
        f.force_fault,
        energy_term(f.scalars, EnergyKind::Angle, ctx.energy_requested),
        ctx.stress_requested ? &f.scalars->stress[0] : nullptr, f.angles.atomi,
        f.angles.atomj, f.angles.atomk, f.angles.type, state_->device,
        ctx.runtime.host_box, na, f.angles.n_angles);
}

void AngleFourier::destroy(const DestroyContext& /*ctx*/) {
    if (state_->device)
        cudaFree(state_->device);
    state_->device = nullptr;
}

} // namespace cuda
} // namespace ATV
