/// @file tests/cuda/scf/internal/test_esp_fit.cu
#include "../../../../src/cuda/scf/internal/esp_fit.cuh"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"
#include "atomiverse/cuda/device/compat/thrust/sequence.h"
#include "atomiverse/cuda/device/error.cuh"
#include <gtest/gtest.h>

namespace ATV
{

TEST(EspFit, ElectronicPotentialIntegratesCartesianGPair)
{
    ATV::cuda::scf::SCFWorkspace ws;
    ws.n_shells = ws.n_prim = 1;
    ws.n_cart = 15;
    ws.max_l = 4;
    thrust::device_vector<double> alpha(1, 0.5);
    thrust::device_vector<double> unit(1, 1);
    thrust::device_vector<double> origin(3, 0);
    thrust::device_vector<int> atom(1, 0);
    thrust::device_vector<int> angular(1, 4);
    thrust::device_vector<int> shells(ws.n_cart, 0);
    thrust::device_vector<int> cart(ws.n_cart);
    thrust::sequence(cart.begin(), cart.end());
    thrust::device_vector<double> density(ws.n_cart * ws.n_cart, 0);
    density[0] = 1; // Only x^4 x^4 contributes.
    ws.d_shell_alpha = alpha.data().get();
    ws.d_shell_coeff = unit.data().get();
    ws.d_atom_pos = origin.data().get();
    ws.d_shell_atom = atom.data().get();
    ws.d_ao_shell = shells.data().get();
    ws.d_shell_L = angular.data().get();
    ws.d_ao_cart = cart.data().get();

    cpu::Frame frame(1);
    ATV::cuda::scf::internal::EspFit fit(frame, {{0, 0, 0}}, std::nullopt);
    fit.prepare(nullptr, &ws);
    const auto* out = fit.electronic_potential(ws, density.data().get());
    double value = 0.0;
    ATV_CUDA_CHECK(cudaMemcpy(&value, out, sizeof(value), cudaMemcpyDeviceToHost));
    // Integral of x^8 exp(-r^2)/r: angular factor 4π/9, radial Γ(5)/2.
    EXPECT_NEAR(value, 16 * units::pi / 3, 1e-12);
}

} // namespace ATV
