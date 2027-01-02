/// @file tests/cuda/potentials/energy_term_helpers.h
/// @brief Shared check that a CUDA force-field style reports its energy in its
///        own per-term scalar (`energy_pair` / `_bond` / `_angle` /
///        `_dihedral` / `_improper`) exactly as the same-settings CPU style
///        writes `kEnergyPair` / `kEnergyBond` / …, so `energy` is the sum of
///        the terms on both backends (LAMMPS thermo `epair ebond eangle edihed
///        eimp`). Bonded styles are driven directly (one launch on a fresh
///        Frame); the pair styles use pair_energy_term_helpers.h.
#pragma once

#include <cmath>
#include <initializer_list>
#include <type_traits>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/force_codec.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "cuda/precision_helpers.h"

namespace atv_test::potentials
{

/// CUDA vs CPU of the same style: summation order in FP64; in FP32,
/// inverse-power forces amplify coordinate rounding in the 64-site sums.
inline constexpr double kParity = atv_test::tolerance<ATV::cuda::force_t>(1e-9, 12 * 64);
/// CUDA vs CPU through a reciprocal mesh: in FP32, mesh spreading and FFT
/// stages also propagate the rounded 64-site force inputs.
inline constexpr double kMeshParity = atv_test::tolerance<ATV::cuda::force_t>(1e-7, 12 * 64 * 8);
/// A term against its total on one backend (same addends, other order).
inline constexpr double kSelf = 1e-12;

struct TermKey
{
    const char* name;
    const ATV::MetaKey<double>* key;
};
inline const TermKey kTerms[5] = {{"pair", &ATV::kEnergyPair},
                                  {"bond", &ATV::kEnergyBond},
                                  {"angle", &ATV::kEnergyAngle},
                                  {"dihedral", &ATV::kEnergyDihedral},
                                  {"improper", &ATV::kEnergyImproper}};

inline double rel(double ref, double tol) { return tol * (1.0 + std::abs(ref)); }

/// @brief One style alone: its term carries the whole energy on both
///        backends and matches CPU; every other term stays exactly 0.
inline void expect_only_term(const ATV::cpu::Frame& gpu, const ATV::cpu::Frame& cpu, const ATV::MetaKey<double>& term,
                             double parity)
{
    using ATV::kEnergy;
    const double e_gpu = gpu.meta.get(kEnergy);
    const double e_cpu = cpu.meta.get(kEnergy);
    ASSERT_GT(std::abs(e_cpu), 1e-6) << "vacuous: the style has no energy";
    for (const TermKey& t : kTerms)
    {
        const double g = gpu.meta.get(*t.key);
        const double c = cpu.meta.get(*t.key);
        if (t.key == &term)
        {
            EXPECT_NEAR(g, e_gpu, rel(e_gpu, kSelf)) << t.name << " (CUDA)";
            EXPECT_NEAR(c, e_cpu, rel(e_cpu, kSelf)) << t.name << " (CPU)";
            EXPECT_NEAR(g, c, rel(c, parity)) << t.name << " CUDA vs CPU";
        }
        else
        {
            EXPECT_EQ(g, 0.0) << t.name << " (CUDA)";
            EXPECT_EQ(c, 0.0) << t.name << " (CPU)";
        }
    }
    EXPECT_NEAR(e_gpu, e_cpu, rel(e_cpu, parity));
}

// ── Bonded styles, driven directly (one launch on a fresh Frame) ──────────

inline constexpr double kBondedBox = 14.0;

/// Independent copies of three five-atom chains with off-plane kinks: 4 bonds, 3 angles, 2
/// dihedrals and 2 impropers per chain, two types each; chain 2 is wrapped
/// through x = L.
inline ATV::cpu::Frame chains_frame(int copies = 1)
{
    using namespace ATV;
    constexpr int kPer = 5;
    const int kChains = 3 * copies;
    const int n = kChains * kPer;
    cpu::Frame f(n);
    for (int c = 0; c < kChains; ++c)
    {
        for (int k = 0; k < kPer; ++k)
        {
            const int i = c * kPer + k;
            const int shape = c % 3;
            const double x = 1.0 + 4.0 * shape + 1.1 * k + (shape == 2 ? 3.0 : 0.0);
            f.span(kAtom_x)[i] = std::fmod(x, kBondedBox);
            f.span(kAtom_y)[i] = 3.0 + 3.5 * shape + 0.9 * (k % 2) + 0.07 * k * k;
            // Bond lengths stay in 1.1–1.8 Å, inside both FENE R0.
            f.span(kAtom_z)[i] = 5.0 + 0.5 * std::sin(1.9 * k + shape);
        }
    }
    for (int i = 0; i < n; ++i)
    {
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_type)[i] = i % 2;
        f.span(kAtom_charge)[i] = 0.0;
    }
    f.box = cpu::Box::cubic(kBondedBox);
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    for (int c = 0; c < kChains; ++c)
    {
        const int b = c * kPer;
        for (int k = 0; k + 1 < kPer; ++k)
            f.add_bond(b + k, b + k + 1, k % 2);
        for (int k = 0; k + 2 < kPer; ++k)
            f.add_angle(b + k, b + k + 1, b + k + 2, k % 2);
        for (int k = 0; k + 3 < kPer; ++k)
            f.add_dihedral(b + k, b + k + 1, b + k + 2, b + k + 3, k % 2);
        f.add_improper(b + 0, b + 1, b + 2, b + 3, 0);
        f.add_improper(b + 1, b + 2, b + 3, b + 4, 1);
    }
    f.build_special_list();
    return f;
}

/// Device copy of `chains_frame()` plus a Context carrying its cell.
struct ChainsDeviceInput
{
    ATV::cuda::Frame frame;
    ATV::cuda::Context context;
    explicit ChainsDeviceInput(const ATV::cpu::Frame& source) : frame(ATV::cpu::to_cuda(source))
    {
        ATV::cuda::geom_t cell[9];
        for (int k = 0; k < 9; ++k)
            cell[k] = source.box.cell()(k / 3, k % 3);
        context.host_box.assign_cell(cell);
    }
    ~ChainsDeviceInput() { ATV::cuda::destroy(frame); }
    ChainsDeviceInput(const ChainsDeviceInput&) = delete;
    ChainsDeviceInput& operator=(const ChainsDeviceInput&) = delete;
};

/// @brief Launch the CPU and the CUDA style once on `chains_frame()` and
///        check that `term` alone carries the energy on both backends.
template <class CpuStyle, class CudaStyle>
void expect_bonded_term(CpuStyle cpu_style, CudaStyle cuda_style, const ATV::MetaKey<double>& term)
{
    using namespace ATV;
    cpu::Frame cpu_frame = chains_frame();
    cpu::Context cpu_ctx;
    cpu_style.build({cpu_ctx, cpu_frame});
    cpu_style.launch({cpu_ctx, cpu_frame, 0, 0, true, true});
    cpu_style.destroy({cpu_ctx, cpu_frame});

    cpu::Frame host = chains_frame();
    ChainsDeviceInput input(host);
    cuda::BuildContext build{input.context, input.frame};
    cuda_style.build(build);
    cuda_style.launch({input.context, input.frame, 0, 0});
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    cuda::to_cpu(input.frame, host);
    cuda_style.destroy({input.context, input.frame});
    expect_only_term(host, cpu_frame, term, kParity);
}

/// Compare a single launch on chains with exactly representable coordinates,
/// with energy and virial, and the forces of a launch for forces alone.
template <class CpuStyle, class CudaStyle>
void expect_torsion_parity(ATV::cpu::Frame& frame, CpuStyle ref, CudaStyle style,
                           std::initializer_list<const ATV::MetaKey<double>*> terms)
{
    using namespace ATV;
    ChainsDeviceInput input(frame);
    cpu::Context ctx;
    ref.build({ctx, frame});
    ref.launch({ctx, frame, 0, 0});
    ref.destroy({ctx, frame});
    style.build({input.context, input.frame});
    style.launch({input.context, input.frame, 0, 0});
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    cpu::Frame result(frame.nlocal());
    cuda::to_cpu(input.frame, result);
    ChainsDeviceInput forces_input(frame);
    cuda::LaunchContext forces_only{forces_input.context, forces_input.frame, 0, 0};
    forces_only.energy_requested = forces_only.stress_requested = false;
    ATV_CUDA_CHECK(cudaMemset(forces_input.frame.atoms.fx, 0,
                              3 * static_cast<std::size_t>(forces_input.frame.capacity()) * sizeof(cuda::fixed_t)));
    style.launch(forces_only);
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    cpu::Frame forces(frame.nlocal());
    cuda::to_cpu(forces_input.frame, forces);
    style.destroy({input.context, input.frame});
    for (const auto* term : terms)
    {
        const double energy = frame.meta.get(*term);
        ASSERT_GT(std::abs(energy), 0);
        EXPECT_NEAR(result.meta.get(*term), energy, 1e-9 * std::abs(energy));
    }
    // At most two tuples per atom truncate under one force tick each.
    constexpr double force_floor =
        cuda::kPrecisionMode == cuda::PrecisionMode::Double ? 0.0 : 2 * cuda::kForceFixedResolution;
    for (auto axis : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        const auto cpu_force = frame.span(axis);
        for (const auto* gpu : {&result, &forces})
        {
            const auto gpu_force = gpu->span(axis);
            for (int i = 0; i < frame.nlocal(); ++i)
            {
                EXPECT_NEAR(gpu_force[i], cpu_force[i], std::max(1e-9 * std::abs(cpu_force[i]), force_floor))
                    << "atom " << i << (gpu == &forces ? ", forces alone" : "");
            }
        }
    }
    for (int i = 0; i < 6; ++i)
    {
        const double expected = frame.meta.get(kStress)[i];
        EXPECT_NEAR(result.meta.get(kStress)[i], expected, 1e-9 * std::abs(expected)) << i;
    }
}

} // namespace atv_test::potentials
