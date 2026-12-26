#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/point_charges.h"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"
#include "atomiverse/cuda/scf/internal/point_charges.cuh"

namespace ATV::cuda::scf {
namespace {
// A single s primitive and a prescribed density isolate the embedding
// contractions from the eigensolver and SCF stopping criterion.
class PointCharges : public ::testing::Test {
  protected:
    thrust::device_vector<double> origin =
        thrust::device_vector<double>(3, 0.0);
    thrust::device_vector<double> one = thrust::device_vector<double>(1, 1.0);
    thrust::device_vector<int> zero = thrust::device_vector<int>(1, 0);
    thrust::device_vector<int> z = thrust::device_vector<int>(1, 1);
    thrust::device_vector<double> core = thrust::device_vector<double>(1),
                                  energy = thrust::device_vector<double>(1),
                                  force = thrust::device_vector<double>(3);
    SCFWorkspace ws;
    const std::vector<cpu::EmbeddingSite> sites{{.3, .2, .7, .25},
                                                {-.4, .8, .6, -.125}};
    const std::vector<cpu::scf::native::Atom> atoms{{1, {0, 0, 0}}};
    const double unit = 1;
    const std::vector<cpu::scf::native::Shell> shells{
        {1, &unit, &unit, {0, 0, 0}, 0, 0}};
    const cpu::scf::internal::PointChargeEmbedding reference{sites};
    internal::PointCharges device;

    void SetUp() override {
        ws.n = ws.natm = ws.n_prim = 1;
        ws.d_shell_alpha = ws.d_shell_coeff = ws.P =
            thrust::raw_pointer_cast(one.data());
        ws.d_atom_pos = ws.d_shell_center =
            thrust::raw_pointer_cast(origin.data());
        ws.d_shell_atom = ws.d_ao_shell = ws.d_ao_cart = ws.d_shell_L =
            thrust::raw_pointer_cast(zero.data());
        ws.d_atom_Z = thrust::raw_pointer_cast(z.data());
        ws.d_gradient = thrust::raw_pointer_cast(force.data());
        ws.Hcore = thrust::raw_pointer_cast(core.data());
        ws.d_V_nuc = thrust::raw_pointer_cast(energy.data());
    }
};

TEST_F(PointCharges, PrepareRejectsNonfiniteInput) {
    const auto bad = std::numeric_limits<double>::infinity();
    EXPECT_THROW(device.prepare(ws, {{0, 0, bad, 0}}, false, nullptr),
                 std::invalid_argument);
    EXPECT_THROW(device.prepare(ws, {{0, 0, 0, bad}}, false, nullptr),
                 std::invalid_argument);
}

TEST_F(PointCharges, PrepareMatchesCpuPotentialAndClassicalEnergy) {
    device.prepare(ws, sites, true, nullptr);
    EXPECT_NEAR(double(core[0]), reference.core_matrix(shells)(0, 0), 1e-13);
    EXPECT_NEAR(double(energy[0]),
                reference.nuclear_energy(atoms) + reference.self_energy(),
                1e-13);
}

TEST_F(PointCharges, PrepareRejectsCoincidentNucleusEvenAtZeroCharge) {
    EXPECT_THROW(device.prepare(ws, {{0, 0, 0, 0}}, false, nullptr),
                 std::invalid_argument);
}

TEST_F(PointCharges, PrepareRejectsCoincidentPairOnlyWithSelfEnergy) {
    const std::vector<cpu::EmbeddingSite> pair(2, sites.front());
    EXPECT_THROW(device.prepare(ws, pair, true, nullptr),
                 std::invalid_argument);
    internal::PointCharges external;
    EXPECT_NO_THROW(external.prepare(ws, pair, false, nullptr));
}

TEST_F(PointCharges, AddForcesMatchesCpuCenterAndSiteDerivatives) {
    device.prepare(ws, sites, true, nullptr);
    device.add_forces(ws, nullptr);
    std::vector<cpu::EmbeddingForce> reaction;
    device.retrieve(reaction, nullptr);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    const xt::xtensor<double, 2> density = xt::ones<double>({1, 1});
    xt::xtensor<double, 2> qm = xt::zeros<double>({1, 3});
    xt::xtensor<double, 2> mm = xt::zeros<double>({2, 3});
    reference.accumulate_qm_center_gradient(qm, shells, density, {0}, atoms);
    reference.accumulate_site_gradient(mm, shells, density, atoms);
    reference.accumulate_self_gradient(mm);
    const double scale = -units::kHartreePerBohrInEvPerAngstrom;
    for (int d = 0; d < 3; ++d)
        EXPECT_NEAR(double(force[d]), qm(0, d) * scale, 1e-11);
    ASSERT_EQ(reaction.size(), sites.size());
    for (int i = 0; i < 2; ++i) {
        EXPECT_NEAR(reaction[i].fx, mm(i, 0) * scale, 1e-11);
        EXPECT_NEAR(reaction[i].fy, mm(i, 1) * scale, 1e-11);
        EXPECT_NEAR(reaction[i].fz, mm(i, 2) * scale, 1e-11);
    }
}
} // namespace
} // namespace ATV::cuda::scf
