/// @file cuda/potentials/angle_harmonic.cu
/// @brief CUDA AngleHarmonic — V = K(θ − θ₀)² (kernel + class).

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/energy_term.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "internal/topology_types.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <stdexcept>

namespace ATV {
namespace cuda {

struct AngleHarmonic::State {
    force_t* d_K = nullptr;
    force_t* d_theta0 = nullptr; // in radians
    int n_types = 0;
};

AngleHarmonic::AngleHarmonic(std::vector<double> K, std::vector<double> theta0)
    : K_(std::move(K)), theta0_(std::move(theta0)),
      state_(std::make_unique<State>()) {
    if (K_.empty() || K_.size() != theta0_.size())
        throw std::invalid_argument("AngleHarmonic: supply nonempty K and "
                                    "theta0 tables of equal length");
    for (std::size_t i = 0; i < K_.size(); ++i)
        if (!std::isfinite(K_[i]) || !std::isfinite(theta0_[i]))
            throw std::invalid_argument(
                "AngleHarmonic: coefficients must be finite");
}

AngleHarmonic::~AngleHarmonic() = default;
AngleHarmonic::AngleHarmonic(AngleHarmonic&&) noexcept = default;
AngleHarmonic& AngleHarmonic::operator=(AngleHarmonic&&) noexcept = default;

namespace {

__global__ __launch_bounds__(ATV::cuda::kDefaultBlock, 4) void harmonic_angle_k(
    const pos_t* __restrict__ x, const pos_t* __restrict__ y,
    const pos_t* __restrict__ z, fixed_t* __restrict__ fx,
    fixed_t* __restrict__ fy, fixed_t* __restrict__ fz, ForceFault* fault,
    EnergyTerm energy, acc_t* __restrict__ stress, const int* __restrict__ ai,
    const int* __restrict__ aj, const int* __restrict__ ak,
    const int* __restrict__ at, const force_t* __restrict__ K,
    const force_t* __restrict__ theta0, cuda::Box box_arg, int n_angles,
    const int* __restrict__ live, const int* enabled) {
    if (enabled && !*enabled)
        return;
    const auto box = box_arg.current().as<force_t>();
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Tail lanes contribute zero and still participate in the CUB collective.
    acc_t v = 0;
    acc_t my_v[6] = {};
    DeferredForceAdds<9> adds;

    if (idx < n_angles && idx < *live) {
        int i = ai[idx], j = aj[idx], k = ak[idx];
        int type = at[idx];

        // Vectors from center atom j
        force_t rij_x = x[i] - x[j], rij_y = y[i] - y[j], rij_z = z[i] - z[j];
        force_t rkj_x = x[k] - x[j], rkj_y = y[k] - y[j], rkj_z = z[k] - z[j];

        // Minimum image via cached inv_l on the by-value Box
        // (cuda-md-review-cleanup-04-box-by-value-pbc).
        box.min_image(rij_x, rij_y, rij_z);
        box.min_image(rkj_x, rkj_y, rkj_z);

        force_t rij2 = rij_x * rij_x + rij_y * rij_y + rij_z * rij_z;
        force_t rkj2 = rkj_x * rkj_x + rkj_y * rkj_y + rkj_z * rkj_z;
        const force_t rt = sqrt(rij2) * sqrt(rkj2);

        force_t cos_theta =
            (rij_x * rkj_x + rij_y * rkj_y + rij_z * rkj_z) / rt;
        cos_theta = fmin(fmax(cos_theta, force_t(-1)), force_t(1));
        force_t theta = acos(cos_theta);
        force_t dtheta = theta - theta0[type];

        const force_t kd = K[type] * dtheta;
        v = acc_t(kd * dtheta);

        // LAMMPS angle_harmonic.cpp floors only the force denominator.
        // Divide by the squared lengths directly to limit cancellation
        // between the two projections on nearly parallel legs.
        const force_t sine =
            fmax(force_t(0.001), sqrt(force_t(1) - cos_theta * cos_theta));
        const force_t a = -force_t(2) * kd / sine;
        const force_t a11 = a * cos_theta / rij2;
        const force_t a22 = a * cos_theta / rkj2;
        const force_t a12 = -a / rt;

        force_t fi_x = a11 * rij_x + a12 * rkj_x;
        force_t fi_y = a11 * rij_y + a12 * rkj_y;
        force_t fi_z = a11 * rij_z + a12 * rkj_z;

        force_t fk_x = a22 * rkj_x + a12 * rij_x;
        force_t fk_y = a22 * rkj_y + a12 * rij_y;
        force_t fk_z = a22 * rkj_z + a12 * rij_z;

        adds.add(0, fx, i, fi_x, fault);
        adds.add(1, fy, i, fi_y, fault);
        adds.add(2, fz, i, fi_z, fault);
        adds.add(3, fx, k, fk_x, fault);
        adds.add(4, fy, k, fk_y, fault);
        adds.add(5, fz, k, fk_z, fault);
        adds.add(6, fx, j, -(fi_x + fk_x), fault);
        adds.add(7, fy, j, -(fi_y + fk_y), fault);
        adds.add(8, fz, j, -(fi_z + fk_z), fault);

        // Angle virial (LAMMPS ev_tally convention):
        //   v_ab = r_ij_a·F_i_b + r_kj_a·F_k_b  (atom j contributes
        //   nothing extra thanks to translation invariance.)
        my_v[0] = acc_t(rij_x * fi_x + rkj_x * fk_x);
        my_v[1] = acc_t(rij_y * fi_y + rkj_y * fk_y);
        my_v[2] = acc_t(rij_z * fi_z + rkj_z * fk_z);
        my_v[3] = acc_t(rij_x * fi_y + rkj_x * fk_y);
        my_v[4] = acc_t(rij_x * fi_z + rkj_x * fk_z);
        my_v[5] = acc_t(rij_y * fi_z + rkj_y * fk_z);
    }

    // Reduce energy and six virial components in one CUB collective.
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

void AngleHarmonic::build(const BuildContext& ctx) {
    int nt = static_cast<int>(K_.size());
    internal::require_topology_types(name().c_str(), ctx.frame.angles.type,
                                     ctx.frame.n_angles(), nt);
    state_->n_types = nt;

    // theta0_ is already in RADIANS by API contract (matches the CPU
    // sibling, which uses theta0_[type] directly and is tested via the
    // PE benchmark passing `109.5° * π/180`). The previous extra
    // multiplication by `kDegToRad` here shrank θ₀ by another factor of
    // π/180, so e.g. 109.5°→1.91 rad became 1.91·0.01745≈0.0334 rad.
    // Every angle then evaluated V ≈ K·(1.91)² instead of K·(0)² at
    // equilibrium → ~9× over-count vs CPU/LAMMPS in stage 1 of the MSU
    // PE deck, plus mis-aligned restoring forces.
    std::vector<force_t> theta0_dev(nt);
    const std::vector<force_t> K_dev(K_.begin(), K_.end());
    for (int i = 0; i < nt; ++i)
        theta0_dev[i] = static_cast<force_t>(theta0_[i]);

    ATV::cuda::device_malloc(&state_->d_K, nt * sizeof(force_t));
    ATV::cuda::device_malloc(&state_->d_theta0, nt * sizeof(force_t));
    cudaMemcpy(state_->d_K, K_dev.data(), nt * sizeof(force_t),
               cudaMemcpyHostToDevice);
    cudaMemcpy(state_->d_theta0, theta0_dev.data(), nt * sizeof(force_t),
               cudaMemcpyHostToDevice);
}

void AngleHarmonic::compute(const LaunchContext& ctx) {
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& f = ctx.frame;
    int na = f.n_angles();
    if (na == 0)
        return;

    int block = kDefaultBlock;
    int grid = grid_size(static_cast<int>(na));
    constexpr int shmem = 0;
    harmonic_angle_k<<<grid, block, shmem, stream>>>(
        f.atoms.x, f.atoms.y, f.atoms.z, f.atoms.fx, f.atoms.fy, f.atoms.fz,
        f.force_fault,
        energy_term(f.scalars, EnergyKind::Angle, ctx.energy_requested),
        ctx.stress_requested ? &f.scalars->stress[0] : nullptr, f.angles.atomi,
        f.angles.atomj, f.angles.atomk, f.angles.type, state_->d_K,
        state_->d_theta0, ctx.runtime.host_box, na, f.angles.n_angles,
        ctx.runtime.opt.enabled);
}

void AngleHarmonic::destroy(const DestroyContext& /*ctx*/) {
    cudaFree(state_->d_K);
    cudaFree(state_->d_theta0);
    *state_ = {};
}

} // namespace cuda
} // namespace ATV
