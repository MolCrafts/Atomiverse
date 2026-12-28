/// Port of LAMMPS src/MOLECULE/angle_charmm.cpp and src/angle.cpp
/// (e8c4c278a8). Copyright (2003) Sandia Corporation. GNU GPL.
/// Harmonic bend from LAMMPS src/MOLECULE/angle_harmonic.cpp (e8c4c278a8).
/// Squared cosine derivative from LAMMPS src/MOLECULE/angle_cosine_squared.cpp
/// (c7ae612a9497437412cb787b78769570f48653dd).
#pragma once
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/energy_term.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include <cmath>

namespace ATV::cuda::internal {
// Spread sparse bonded work over more SMs than a full-size force block.
inline constexpr int kAngleBlock = 64;

template <bool Endpoint, bool CosineSquared = false>
__global__ __launch_bounds__(kAngleBlock, 4) void harmonic_angle_k(
    const pos_t* __restrict__ x, const pos_t* __restrict__ y,
    const pos_t* __restrict__ z, fixed_t* __restrict__ fx,
    fixed_t* __restrict__ fy, fixed_t* __restrict__ fz, ForceFault* fault,
    EnergyTerm energy, acc_t* __restrict__ stress, const int* __restrict__ ai,
    const int* __restrict__ aj, const int* __restrict__ ak,
    const int* __restrict__ at, const force_t* __restrict__ K,
    const force_t* __restrict__ theta0, const force_t* __restrict__ Kub,
    const force_t* __restrict__ r0, cuda::Box box_arg, int n_angles,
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
        if (CosineSquared && (rij2 == 0 || rkj2 == 0)) {
            // A faulted lane still participates in the block reduction.
            raise_force_fault(fault, ForceFault::kConversion, j);
        } else {
            const force_t rt = sqrt(rij2) * sqrt(rkj2);

            force_t cos_theta =
                (rij_x * rkj_x + rij_y * rkj_y + rij_z * rkj_z) / rt;
            cos_theta = fmin(fmax(cos_theta, force_t(-1)), force_t(1));
            // The squared cosine table stores cos(theta0). Its derivative
            // stays finite at either collinear limit.
            force_t a;
            if constexpr (CosineSquared) {
                const force_t delta = cos_theta - theta0[type];
                const force_t kd = K[type] * delta;
                v = acc_t(kd * delta);
                a = force_t(2) * kd;
            } else {
                const force_t dtheta = acos(cos_theta) - theta0[type];
                const force_t kd = K[type] * dtheta;
                v = acc_t(kd * dtheta);
                // LAMMPS floors only the harmonic bend denominator.
                const force_t sine = fmax(
                    force_t(0.001), sqrt(force_t(1) - cos_theta * cos_theta));
                a = -force_t(2) * kd / sine;
            }
            // Divide directly to limit cancellation on nearly parallel legs.
            const force_t a11 = a * cos_theta / rij2;
            const force_t a22 = a * cos_theta / rkj2;
            const force_t a12 = -a / rt;

            force_t fi_x = a11 * rij_x + a12 * rkj_x;
            force_t fi_y = a11 * rij_y + a12 * rkj_y;
            force_t fi_z = a11 * rij_z + a12 * rkj_z;

            force_t fk_x = a22 * rkj_x + a12 * rij_x;
            force_t fk_y = a22 * rkj_y + a12 * rij_y;
            force_t fk_z = a22 * rkj_z + a12 * rij_z;

            if constexpr (Endpoint) {
                // The two wrapped legs select the molecular image. Never wrap
                // their difference again, even beyond half the cell.
                const force_t dx = rkj_x - rij_x, dy = rkj_y - rij_y,
                              dz = rkj_z - rij_z;
                const force_t r = sqrt(dx * dx + dy * dy + dz * dz);
                const force_t dr = r - r0[type], spring = Kub[type] * dr;
                const force_t q = r > 0 ? -force_t(2) * spring / r : 0;
                v += acc_t(spring * dr);
                fi_x -= q * dx;
                fi_y -= q * dy;
                fi_z -= q * dz;
                fk_x += q * dx;
                fk_y += q * dy;
                fk_z += q * dz;
            }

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
    }

    // Reduce energy and six virial components in one CUB collective.
    ::cuda::std::array<acc_t, 7> my_vals = {v,       my_v[0], my_v[1], my_v[2],
                                            my_v[3], my_v[4], my_v[5]};

    // Null energy/stress: the step has no eflag/vflag (LAMMPS ev_set). The
    // pointers are uniform, so skipping the collective is safe.
    if (energy || stress != nullptr) {
        using Reduce =
            cub::BlockReduce<::cuda::std::array<acc_t, 7>, kAngleBlock>;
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

template <bool Endpoint, bool CosineSquared = false>
inline void launch_harmonic_angle(const LaunchContext& ctx, const force_t* K,
                                  const force_t* theta0,
                                  const force_t* Kub = nullptr,
                                  const force_t* r0 = nullptr) {
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& f = ctx.frame;
    int na = f.n_angles();
    if (na == 0)
        return;

    constexpr int block = kAngleBlock;
    int grid = grid_size(na, block);
    constexpr int shmem = 0;
    harmonic_angle_k<Endpoint, CosineSquared><<<grid, block, shmem, stream>>>(
        f.atoms.x, f.atoms.y, f.atoms.z, f.atoms.fx, f.atoms.fy, f.atoms.fz,
        f.force_fault,
        energy_term(f.scalars, EnergyKind::Angle, ctx.energy_requested),
        ctx.stress_requested ? &f.scalars->stress[0] : nullptr, f.angles.atomi,
        f.angles.atomj, f.angles.atomk, f.angles.type, K, theta0, Kub, r0,
        ctx.runtime.host_box, na, f.angles.n_angles, ctx.runtime.opt.enabled);
}

} // namespace ATV::cuda::internal
