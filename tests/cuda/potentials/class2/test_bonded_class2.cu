/// @file tests/cuda/potentials/class2/test_bonded_class2.cu
/// @brief Unit: the CUDA class2 bond, angle, dihedral and improper styles
///        against the same-rows CPU styles (term energy, every force
///        component, six virial components) on kinked chains, one wrapped
///        through the periodic boundary, with sparse topology type IDs.
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/potentials/class2/angle_class2.h"
#include "atomiverse/cpu/potentials/class2/bond_class2.h"
#include "atomiverse/cpu/potentials/class2/dihedral_class2.h"
#include "atomiverse/cpu/potentials/class2/improper_class2.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/potentials/class2/angle_class2.cuh"
#include "atomiverse/cuda/potentials/class2/bond_class2.cuh"
#include "atomiverse/cuda/potentials/class2/dihedral_class2.cuh"
#include "atomiverse/cuda/potentials/class2/improper_class2.cuh"

using namespace ATV;

namespace {

constexpr bool kFloat = std::is_same_v<cuda::force_t, float>;
constexpr double kParity = kFloat ? 1e-4 : 1e-9;
constexpr double kBox = 14.0;
constexpr int kTypeA = 3, kTypeB = 17; // sparse topology type IDs

/// Three five-atom chains with off-plane kinks; chain 2 is wrapped through
/// x = L. Each chain has 4 bonds, 3 angles, 2 dihedrals and 2 impropers
/// alternating between the two topology types.
cpu::Frame chains() {
    constexpr int kChains = 3, kPer = 5, n = kChains * kPer;
    cpu::Frame f(n);
    for (int c = 0; c < kChains; ++c)
        for (int k = 0; k < kPer; ++k) {
            const int i = c * kPer + k;
            const double x = 1.0 + 4.0 * c + 1.1 * k + (c == 2 ? 3.0 : 0.0);
            f.span(kAtom_x)[i] = std::fmod(x, kBox);
            f.span(kAtom_y)[i] = 3.0 + 3.5 * c + 0.9 * (k % 2) + 0.07 * k * k;
            f.span(kAtom_z)[i] = 5.0 + 0.5 * std::sin(1.9 * k + c);
            f.span(kAtom_tag)[i] = i;
            f.span(kAtom_mass)[i] = 1.0;
        }
    f.box = cpu::Box::cubic(kBox);
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    auto type = [](int k) { return k % 2 ? kTypeB : kTypeA; };
    for (int c = 0; c < kChains; ++c) {
        const int b = c * kPer;
        for (int k = 0; k + 1 < kPer; ++k)
            f.add_bond(b + k, b + k + 1, type(k));
        for (int k = 0; k + 2 < kPer; ++k)
            f.add_angle(b + k, b + k + 1, b + k + 2, type(k));
        for (int k = 0; k + 3 < kPer; ++k)
            f.add_dihedral(b + k, b + k + 1, b + k + 2, b + k + 3, type(k));
        f.add_improper(b + 0, b + 1, b + 2, b + 3, kTypeA);
        f.add_improper(b + 1, b + 2, b + 3, b + 4, kTypeB);
    }
    f.build_special_list();
    return f;
}

std::vector<BondClass2Coeff> bonds() {
    return {{kTypeA, 1.05, 30.0, -40.0, 55.0}, {kTypeB, 1.2, 22.0, 15.0, 8.0}};
}
std::vector<AngleClass2Coeff> angles() {
    return {
        {kTypeA, 2.0, 4.0, -2.5, 1.2, 3.1, 1.1, 1.15, 1.8, 2.4, 1.05, 1.2},
        {kTypeB, 1.9, 3.0, 1.5, -0.6, -2.0, 1.2, 1.1, -1.3, 0.7, 1.15, 1.0}};
}
std::vector<DihedralClass2Coeff> dihedrals() {
    DihedralClass2Coeff a{kTypeA,
                          {0.6, -0.4, 0.25},
                          {0.3, 2.1, -1.0},
                          {1.1, -0.7, 0.4},
                          1.15,
                          {0.5, 0.2, -0.3},
                          {-0.4, 0.6, 0.1},
                          1.05,
                          1.2,
                          {0.3, -0.2, 0.15},
                          {-0.25, 0.35, 0.05},
                          1.9,
                          2.0,
                          -0.8,
                          1.95,
                          2.05,
                          2.5,
                          1.1,
                          1.15};
    DihedralClass2Coeff b = a;
    b.type_id = kTypeB;
    b.k = {-0.3, 0.5, 0.2};
    b.phase = {1.0, 0.0, 2.5};
    b.aat_m = 1.3;
    b.bb13_n = -1.7;
    return {a, b};
}
std::vector<ImproperClass2Coeff> impropers() {
    return {{kTypeA, 3.8, -0.34, -1.7, 3.1, 0.85, 1.6, 1.8, 2.1},
            {kTypeB, 2.2, 0.2, 0.9, -0.4, 1.3, 1.9, 2.2, 1.7}};
}

struct DeviceInput {
    cuda::Frame frame;
    cuda::Context context;
    explicit DeviceInput(const cpu::Frame& source)
        : frame(cpu::to_cuda(source)) {
        cuda::geom_t cell[9] = {kBox, 0, 0, 0, kBox, 0, 0, 0, kBox};
        context.host_box.assign_cell(cell);
    }
    ~DeviceInput() { cuda::destroy(frame); }
};

template <class CpuStyle, class CudaStyle>
void expect_parity(CpuStyle cpu_style, CudaStyle cuda_style,
                   const MetaKey<double>& term) {
    cpu::Frame c = chains();
    cpu::Context cpu_ctx;
    cpu_style.build({cpu_ctx, c});
    cpu_style.launch({cpu_ctx, c, 0, 0, true, true});
    cpu_style.destroy({cpu_ctx, c});

    cpu::Frame g = chains();
    DeviceInput input(g);
    cuda_style.build({input.context, input.frame});
    cuda_style.launch({input.context, input.frame, 0, 0});
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    cuda::to_cpu(input.frame, g);
    cuda_style.destroy({input.context, input.frame});

    const double e = c.meta.get(term);
    ASSERT_GT(std::abs(e), 1e-3) << "vacuous: the style has no energy";
    EXPECT_NEAR(g.meta.get(term), e, kParity * (1 + std::abs(e)));
    EXPECT_NEAR(g.meta.get(kEnergy), c.meta.get(kEnergy),
                kParity * (1 + std::abs(e)));
    double fmax = 0;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        for (int i = 0; i < c.nlocal(); ++i)
            fmax = std::max(fmax, std::abs(c.span(key)[i]));
    ASSERT_GT(fmax, 1e-3);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        for (int i = 0; i < c.nlocal(); ++i)
            EXPECT_NEAR(g.span(key)[i], c.span(key)[i], kParity * (1 + fmax))
                << "row " << i;
    double wmax = 0;
    for (int k = 0; k < 6; ++k)
        wmax = std::max(wmax, std::abs(c.meta.get(kStress)[k]));
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(g.meta.get(kStress)[k], c.meta.get(kStress)[k],
                    kParity * (1 + wmax))
            << "virial " << k;
}

} // namespace

TEST(CudaClass2Bonded, BondMatchesCpu) {
    expect_parity(cpu::BondClass2(bonds()), cuda::BondClass2(bonds()),
                  kEnergyBond);
}

TEST(CudaClass2Bonded, AngleMatchesCpu) {
    expect_parity(cpu::AngleClass2(angles()), cuda::AngleClass2(angles()),
                  kEnergyAngle);
}

TEST(CudaClass2Bonded, DihedralMatchesCpu) {
    expect_parity(cpu::DihedralClass2(dihedrals()),
                  cuda::DihedralClass2(dihedrals()), kEnergyDihedral);
}

TEST(CudaClass2Bonded, ImproperMatchesCpu) {
    expect_parity(cpu::ImproperClass2(impropers()),
                  cuda::ImproperClass2(impropers()), kEnergyImproper);
}

// A tuple type without a row is refused at build, naming the type.
TEST(CudaClass2Bonded, MissingRowThrows) {
    cpu::Frame host = chains();
    DeviceInput input(host);
    cuda::BondClass2 style({bonds()[0]});
    try {
        style.build({input.context, input.frame});
        FAIL() << "built without a row for type " << kTypeB;
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("17"), std::string::npos)
            << e.what();
    }
}
