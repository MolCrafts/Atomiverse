/// @file tests/cuda/scf/test_device_integrals.cu
/// @brief GPU integral kernel validation against CPU native (ground truth: libcint).
///
/// Launches GPU kernels, copies results to host, compares element-by-element
/// against CPU native integrals.

#ifdef ATV_HAS_HF

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <random>
#include <vector>

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/basis_data/accessors.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/one_electron.h"
#include "atomiverse/cpu/scf/native_integrals.h"
#include "atomiverse/cpu/scf/rys_eri.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/device_integrals.cuh"
#include "atomiverse/cuda/scf/internal/dense_eri.h"
#include "atomiverse/cuda/scf/internal/eri_pair_order.cuh"
#include "atomiverse/cuda/scf/scf_workspace.cuh"

using namespace ATV;

static constexpr double kA2B = ATV::units::kAngstromInBohr;

// ── Boys function ─────────────────────────────────────────────────────

TEST(DeviceIntegrals, LaunchBoysF0TestMatchesCpu) {
    // Generate test values: 0, small, medium, large
    std::vector<double> h_x = {0,           double(1e-15), double(0.01),
                               double(0.1), double(0.5),   double(1),
                               double(2),   double(5),     double(10),
                               double(50),  double(100)};
    int n = static_cast<int>(h_x.size());

    double *d_x, *d_out;
    cudaMalloc(&d_x, n * sizeof(double));
    cudaMalloc(&d_out, n * sizeof(double));
    cudaMemcpy(d_x, h_x.data(), n * sizeof(double), cudaMemcpyHostToDevice);

    cuda::scf::launch_boys_f0_test(d_x, d_out, n, nullptr);
    cudaDeviceSynchronize();

    std::vector<double> h_out(n);
    cudaMemcpy(h_out.data(), d_out, n * sizeof(double), cudaMemcpyDeviceToHost);

    for (int i = 0; i < n; ++i) {
        double cpu_val = cpu::scf::native::boys_f0(static_cast<double>(h_x[i]));
        EXPECT_NEAR(static_cast<double>(h_out[i]), cpu_val, 1e-6)
            << "Boys F_0 mismatch at x=" << h_x[i];
    }

    cudaFree(d_x);
    cudaFree(d_out);
}

// ── Helper: upload basis data to device ───────────────────────────────

struct DeviceBasis {
    double* d_alpha = nullptr;
    double* d_coeff = nullptr;
    double* d_centers = nullptr;
    int* d_Z = nullptr;
    double* d_pos = nullptr;
    int n_shells, n_prim, natm;

    // Host-side CPU reference
    cpu::scf::internal::IntegralWorkspace ref;

    DeviceBasis() : n_shells(2), natm(2) {
        // Contraction from basis_data::sto3g() — do not retype exponents.
        const auto& h1s = cpu::scf::basis_data::pure_s_sto3g_shell(/*Z=*/1);
        n_prim = static_cast<int>(h1s.alpha.size());

        // Compute CPU reference
        cpu::Frame frame(2);
        frame.span(kAtom_x)[0] = double(0);
        frame.span(kAtom_y)[0] = double(0);
        frame.span(kAtom_z)[0] = double(0);
        frame.span(kAtom_x)[1] = double(0.74);
        frame.span(kAtom_y)[1] = double(0);
        frame.span(kAtom_z)[1] = double(0);
        frame.span(kAtom_mass)[0] = double(1.008);
        frame.span(kAtom_mass)[1] = double(1.008);
        frame.span(kAtom_atomic_number)[0] = 1;
        frame.span(kAtom_atomic_number)[1] = 1;
        frame.box = cpu::Box::cubic(100.0);
        // compute_eri=true: the ERI test reads ref.ERI directly.
        ref = cpu::scf::internal::IntegralWorkspace{
            frame, cpu::scf::BasisSet::STO3G, 0, true};

        // Build host arrays with PHYSICAL normalization (for GPU kernels).
        std::vector<double> h_alpha(
            static_cast<std::size_t>(n_shells * n_prim));
        std::vector<double> h_coeff(
            static_cast<std::size_t>(n_shells * n_prim));
        double h_centers[6];
        int h_Z[2] = {1, 1};
        double h_pos[6];

        double cx[2] = {0, 0.74 * kA2B};
        for (int s = 0; s < 2; ++s) {
            for (int p = 0; p < n_prim; ++p) {
                h_alpha[static_cast<std::size_t>(s * n_prim + p)] =
                    h1s.alpha[static_cast<std::size_t>(p)];
                h_coeff[static_cast<std::size_t>(s * n_prim + p)] =
                    h1s.coeff[static_cast<std::size_t>(p)]
                    * cpu::scf::native::phys_norm(
                        h1s.alpha[static_cast<std::size_t>(p)]);
            }
            h_centers[s * 3 + 0] = double(cx[s]);
            h_centers[s * 3 + 1] = double(0);
            h_centers[s * 3 + 2] = double(0);
            h_pos[s * 3 + 0] = double(cx[s]);
            h_pos[s * 3 + 1] = double(0);
            h_pos[s * 3 + 2] = double(0);
        }

        const std::size_t n_ac = static_cast<std::size_t>(n_shells)
                                 * static_cast<std::size_t>(n_prim);
        cudaMalloc(&d_alpha, n_ac * sizeof(double));
        cudaMalloc(&d_coeff, n_ac * sizeof(double));
        cudaMalloc(&d_centers, 6 * sizeof(double));
        cudaMalloc(&d_Z, 2 * sizeof(int));
        cudaMalloc(&d_pos, 6 * sizeof(double));

        cudaMemcpy(d_alpha, h_alpha.data(), n_ac * sizeof(double),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(d_coeff, h_coeff.data(), n_ac * sizeof(double),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(d_centers, h_centers, 6 * sizeof(double),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(d_Z, h_Z, 2 * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pos, h_pos, 6 * sizeof(double), cudaMemcpyHostToDevice);
    }

    ~DeviceBasis() {
        cudaFree(d_alpha);
        cudaFree(d_coeff);
        cudaFree(d_centers);
        cudaFree(d_Z);
        cudaFree(d_pos);
    }
};

// ── 1e integrals: overlap, kinetic, nuclear ───────────────────────

TEST(DeviceIntegrals, Launch1eIntegralsMatchesCpu) {
    DeviceBasis db;
    int nn = db.n_shells * db.n_shells;

    double *d_S, *d_T, *d_V;
    cudaMalloc(&d_S, nn * sizeof(double));
    cudaMalloc(&d_T, nn * sizeof(double));
    cudaMalloc(&d_V, nn * sizeof(double));

    cuda::scf::launch_1e_integrals(d_S, d_T, d_V, db.d_alpha, db.d_coeff,
                                   db.d_centers, db.d_Z, db.d_pos, db.n_shells,
                                   db.n_prim, db.natm, nullptr);
    cudaDeviceSynchronize();

    std::vector<double> h_S(nn), h_T(nn), h_V(nn);
    cudaMemcpy(h_S.data(), d_S, nn * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_T.data(), d_T, nn * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_V.data(), d_V, nn * sizeof(double), cudaMemcpyDeviceToHost);

    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            EXPECT_NEAR(static_cast<double>(h_S[i + j * 2]),
                        static_cast<double>(db.ref.S(i, j)), 5e-7)
                << "S(" << i << "," << j << ") GPU vs CPU mismatch";
            EXPECT_NEAR(static_cast<double>(h_T[i + j * 2]),
                        static_cast<double>(db.ref.T(i, j)), 5e-7)
                << "T(" << i << "," << j << ") GPU vs CPU mismatch";
            EXPECT_NEAR(static_cast<double>(h_V[i + j * 2]),
                        static_cast<double>(db.ref.V(i, j)), 5e-7)
                << "V(" << i << "," << j << ") GPU vs CPU mismatch";
        }

    cudaFree(d_S);
    cudaFree(d_T);
    cudaFree(d_V);
}

// ── 2e integrals: ERI ─────────────────────────────────────────────────

TEST(DeviceIntegrals, LaunchEriMatchesCpu) {
    DeviceBasis db;
    int n4 = 16;

    double* d_ERI;
    cudaMalloc(&d_ERI, n4 * sizeof(double));

    cuda::scf::launch_eri(d_ERI, db.d_alpha, db.d_coeff, db.d_centers,
                          db.n_shells, db.n_prim, nullptr);
    cudaDeviceSynchronize();

    std::vector<double> h_ERI(n4);
    cudaMemcpy(h_ERI.data(), d_ERI, n4 * sizeof(double),
               cudaMemcpyDeviceToHost);

    int n = 2;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < n; ++k)
                for (int l = 0; l < n; ++l) {
                    int idx = i + j * n + k * n * n + l * n * n * n;
                    EXPECT_NEAR(static_cast<double>(h_ERI[idx]),
                                static_cast<double>(db.ref.ERI(i, j, k, l)),
                                5e-7)
                        << "ERI(" << i << "," << j << "," << k << "," << l
                        << ") GPU vs CPU mismatch";
                }

    cudaFree(d_ERI);
}

namespace {

// Four noncollinear, single-primitive shells. The full Cartesian AO maps
// exercise the production s/p launcher, without an SCF or a new test kernel.
struct PrimitiveQuartet {
    std::array<double, 4> alpha{0.43, 1.13, 0.71, 1.67}, coefficient;
    std::array<double, 12> center{0.13,  -0.31, 0.27, 1.22, 0.48,  -0.53,
                                  -0.76, 1.37,  0.64, 0.42, -0.91, 1.51};
    std::array<int, 4> angular, start;
    std::vector<int> ao_shell, ao_cart;
    std::vector<void*> owned;
    cudaStream_t stream = nullptr;
    int n = 0;
    double *d_alpha, *d_coefficient, *d_center, *d_eri;
    int *d_angular, *d_start, *d_ao_shell, *d_ao_cart;

    explicit PrimitiveQuartet(int mask) {
        ATV_CUDA_CHECK(cudaStreamCreate(&stream));
        const double amplitude[4] = {0.83, -0.61, 1.21, 0.47};
        for (int s = 0; s < 4; ++s) {
            angular[s] = (mask >> s) & 1;
            start[s] = n;
            coefficient[s] =
                amplitude[s]
                * (angular[s] ? cpu::scf::native::phys_norm_p(alpha[s])
                              : cpu::scf::native::phys_norm(alpha[s]));
            for (int cart = 0; cart < (angular[s] ? 3 : 1); ++cart) {
                ao_shell.push_back(s);
                ao_cart.push_back(cart);
                ++n;
            }
        }
        d_alpha = copy(alpha);
        d_coefficient = copy(coefficient);
        d_center = copy(center);
        d_angular = copy(angular);
        d_start = copy(start);
        d_ao_shell = copy(ao_shell);
        d_ao_cart = copy(ao_cart);
        allocate(d_eri, n * n * n * n);
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    ~PrimitiveQuartet() {
        cudaStreamSynchronize(stream);
        for (void* p : owned)
            cudaFree(p);
        cudaStreamDestroy(stream);
    }

    template <class T>
    void allocate(T*& p, std::size_t count) {
        ATV_CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
        owned.push_back(p);
    }

    template <class Values>
    auto copy(const Values& values) -> typename Values::value_type* {
        using T = typename Values::value_type;
        T* p = nullptr;
        allocate(p, values.size());
        ATV_CUDA_CHECK(cudaMemcpyAsync(p, values.data(),
                                       values.size() * sizeof(T),
                                       cudaMemcpyHostToDevice, stream));
        return p;
    }

    cpu::scf::native::ShellBlock block(int s) const {
        return {1,
                &alpha[s],
                &coefficient[s],
                {center[s * 3], center[s * 3 + 1], center[s * 3 + 2]},
                angular[s],
                angular[s] ? 3 : 1,
                start[s]};
    }
};

} // namespace

TEST(DeviceIntegrals, LaunchDipoleSpMatchesCpuMultipoles) {
    PrimitiveQuartet input(0b1010);
    const int n = input.n;
    cuda::scf::SCFWorkspace ws;
    ws.n = n;
    ws.n_prim = 1;
    ws.d_shell_alpha = input.d_alpha;
    ws.d_shell_coeff = input.d_coefficient;
    ws.d_shell_center = input.d_center;
    ws.d_shell_L = input.d_angular;
    ws.d_ao_shell = input.d_ao_shell;
    ws.d_ao_cart = input.d_ao_cart;
    double* output;
    std::vector<double> got(3 * n * n);
    input.allocate(output, got.size());
    cuda::scf::launch_position_integrals(output, ws, nullptr, input.stream);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(got.data(), output,
                                   got.size() * sizeof(double),
                                   cudaMemcpyDeviceToHost, input.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));

    std::vector<cpu::scf::native::Shell> shells;
    for (int i = 0; i < n; ++i) {
        const int s = input.ao_shell[i];
        const auto* c = input.center.data() + 3 * s;
        shells.push_back({1,
                          &input.alpha[s],
                          &input.coefficient[s],
                          {c[0], c[1], c[2]},
                          input.angular[s],
                          input.ao_cart[i]});
    }
    const double origin[3]{};
    const cpu::scf::MultipoleIntegrals cpu(shells.data(), n, origin);
    for (int axis = 0; axis < 3; ++axis)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                EXPECT_NEAR(got[axis * n * n + j * n + i],
                            cpu.dipole(axis)(i, j), 1e-12);
}

TEST(DeviceIntegrals, LaunchPositionIntegralsMatchesGaussianMomentsThroughG) {
    // For xxx and zzzz the diagonal is the center times the sixth and
    // eighth Gaussian moments respectively, with original contraction weights.
    PrimitiveQuartet q(0);
    cuda::scf::SCFWorkspace ws;
    ws.n = q.n;
    ws.d_shell_alpha = q.d_alpha;
    ws.d_shell_coeff = q.d_coefficient;
    ws.d_shell_center = q.d_center;
    ws.d_ao_shell = q.d_ao_shell;
    for (int l : {3, 4}) {
        int cart = l == 3 ? 0 : 14;
        const std::array<int, 4> components{cart, cart, cart, cart};
        ws.d_ao_cart = q.copy(components);
        const std::array<int, 4> angular{l, l, l, l};
        const std::array<int, 5> offsets{0, 1, 2, 3, 4};
        ws.d_shell_L = q.copy(angular);
        double* out;
        q.allocate(out, 48);
        cuda::scf::launch_position_integrals(out, ws, q.copy(offsets),
                                             q.stream);
        std::array<double, 48> moments;
        ATV_CUDA_CHECK(cudaMemcpyAsync(moments.data(), out, sizeof(moments),
                                       cudaMemcpyDeviceToHost, q.stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(q.stream));
        for (int i = 0; i < 4; ++i) {
            const double g = 2 * q.alpha[i];
            const double norm = q.coefficient[i] * q.coefficient[i]
                                * std::pow(units::pi / g, 1.5) * 15
                                / (8 * g * g * g) * (l == 4 ? 7 / (2 * g) : 1.);
            for (int d = 0; d < 3; ++d)
                EXPECT_NEAR(moments[16 * d + 5 * i], norm * q.center[3 * i + d],
                            1e-12);
        }
    }
}

TEST(DeviceIntegrals, LaunchResponseEriSpScreensOnlySmallPairProducts) {
    PrimitiveQuartet input(0);
    input.center[9] = 14.;
    cuda::scf::SCFWorkspace ws;
    ws.n = input.n;
    ws.n_prim = 1;
    ws.d_shell_center = input.copy(input.center);
    ws.d_shell_alpha = input.d_alpha;
    ws.d_shell_coeff = input.d_coefficient;
    ws.d_shell_L = input.d_angular;
    ws.d_ao_shell = input.d_ao_shell;
    ws.d_ao_cart = input.d_ao_cart;
    ws.ERI = input.d_eri;
    std::array<double, 256> got;
    ATV_CUDA_CHECK(cudaMemsetAsync(ws.ERI, 0xff, sizeof(got), input.stream));
    cuda::scf::internal::launch_response_eri_sp(ws, input.stream);
    ATV_CUDA_CHECK(cudaMemcpyAsync(got.data(), ws.ERI, sizeof(got),
                                   cudaMemcpyDeviceToHost, input.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    // (03|03) is tiny but must be retained as a bound. (00|33) has
    // separated charge distributions and remains appreciable.
    EXPECT_GT(got[12 * 17], 0.);
    EXPECT_GT(got[15 * 17], 0.); // (33|33) also has a nonzero first index.
    EXPECT_LT(got[12 * 17], 1e-32);
    EXPECT_EQ(got[12], 0.);
    EXPECT_EQ(got[3 * 16], 0.);
    double expected;
    cpu::scf::native::eri_block(input.block(0), input.block(0), input.block(3),
                                input.block(3), &expected);
    EXPECT_GT(expected, 1e-3);
    EXPECT_NEAR(got[15], expected, 2e-12);
    EXPECT_NEAR(got[15 * 16], expected, 2e-12);
}

TEST(DeviceIntegrals, LaunchPositionIntegralsRaisesGAgainstPAndG) {
    PrimitiveQuartet q(0);
    cuda::scf::SCFWorkspace ws;
    ws.n = 3;
    ws.n_prim = 1;
    const std::array<double, 3> alpha{.5, .5, .5}, coeff{1, 1, 1};
    const std::array<double, 9> centers{0, 0, 0, 0, 0, 0, 0, 0, 1};
    const std::array<int, 3> shells{0, 1, 2}, angular{1, 4, 4}, cart{0, 0, 14};
    ws.d_shell_alpha = q.copy(alpha);
    ws.d_shell_coeff = q.copy(coeff);
    ws.d_shell_center = q.copy(centers);
    ws.d_ao_shell = q.copy(shells);
    ws.d_shell_L = q.copy(angular);
    ws.d_ao_cart = q.copy(cart);
    double* out;
    q.allocate(out, 27);
    cuda::scf::launch_position_integrals(out, ws, nullptr, q.stream);
    std::array<double, 27> moments;
    ATV_CUDA_CHECK(cudaMemcpyAsync(moments.data(), out, sizeof(moments),
                                   cudaMemcpyDeviceToHost, q.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(q.stream));
    // <xxxx|x|x> at the origin and <zzzz|z|zzzz> at z = 1.
    const double volume = std::pow(units::pi, 1.5);
    EXPECT_NEAR(moments[1], 15 * volume / 8, 1e-12);
    EXPECT_NEAR(moments[26], 105 * volume / 16, 1e-12);
}

TEST(DeviceIntegrals, LaunchEriSpMatchesCpuThroughHermiteOrderFour) {
    for (int mask = 0; mask < 16; ++mask) {
        PrimitiveQuartet input(mask);
        cuda::scf::internal::EriPairOrder order;
        order.reserve(input.stream);
        // A missing symmetry image must not inherit another quartet's value.
        ATV_CUDA_CHECK(cudaMemsetAsync(input.d_eri, 0xff,
                                       input.n * input.n * input.n * input.n
                                           * sizeof(double),
                                       input.stream));
#ifndef ATV_GPU_HIP
        // The pair reorder and quartet launch must use only reserved storage.
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        ATV_CUDA_CHECK(cudaStreamBeginCapture(
            input.stream, cudaStreamCaptureModeThreadLocal));
#endif
        cuda::scf::launch_eri_sp(
            order, input.d_eri, input.d_alpha, input.d_coefficient,
            input.d_center, input.d_angular, input.d_start, input.d_ao_shell,
            input.d_ao_cart, 4, input.n, 1, input.stream);
        ATV_CUDA_CHECK(cudaGetLastError());
#ifndef ATV_GPU_HIP
        ATV_CUDA_CHECK(cudaStreamEndCapture(input.stream, &graph));
        ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        ATV_CUDA_CHECK(cudaGraphLaunch(exec, input.stream));
        ATV_CUDA_CHECK(cudaGraphExecDestroy(exec));
        ATV_CUDA_CHECK(cudaGraphDestroy(graph));
#endif
        std::vector<double> got(input.n * input.n * input.n * input.n);
        ATV_CUDA_CHECK(cudaMemcpyAsync(got.data(), input.d_eri,
                                       got.size() * sizeof(double),
                                       cudaMemcpyDeviceToHost, input.stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
        for (double value : got)
            ASSERT_TRUE(std::isfinite(value)) << "s/p mask=" << mask;
        for (const auto& shells : {std::array<int, 4>{0, 1, 2, 3},
                                   {0, 0, 0, 0},
                                   {3, 3, 3, 3},
                                   {0, 3, 0, 3},
                                   {0, 3, 1, 3}}) {
            const auto a = input.block(shells[0]), b = input.block(shells[1]),
                       c = input.block(shells[2]), d = input.block(shells[3]);
            std::array<double, 81> reference{};
            cpu::scf::native::eri_block(a, b, c, d, reference.data());
            int index = 0;
            for (int ia = 0; ia < a.n_cart; ++ia)
                for (int ib = 0; ib < b.n_cart; ++ib)
                    for (int ic = 0; ic < c.n_cart; ++ic)
                        for (int id = 0; id < d.n_cart; ++id) {
                            const int mu = a.ao_start + ia,
                                      nu = b.ao_start + ib,
                                      lam = c.ao_start + ic,
                                      sig = d.ao_start + id;
                            const int k =
                                mu
                                + input.n
                                      * (nu + input.n * (lam + input.n * sig));
                            EXPECT_NEAR(got[k], reference[index++], 2e-12)
                                << "s/p mask=" << mask << " tuple=" << mu << ','
                                << nu << ',' << lam << ',' << sig;
                        }
        }
    }
}

TEST(DeviceIntegrals, LaunchEriSpScreensByWeightedPairMagnitude) {
    PrimitiveQuartet q(0);
    cuda::scf::internal::EriPairOrder order;
    order.reserve(q.stream);
    q.alpha.fill(1);
    q.center.fill(0);
    q.center[3] = std::sqrt(90.0);
    q.d_alpha = q.copy(q.alpha);
    q.d_center = q.copy(q.center);
    // (01|01) has total decay 90. Large coefficients lift it above
    // the omission bound even though the unweighted integral is tiny.
    for (double weight : {1.0, 1e4}) {
        q.coefficient.fill(weight);
        q.d_coefficient = q.copy(q.coefficient);
        cuda::scf::launch_eri_sp(
            order, q.d_eri, q.d_alpha, q.d_coefficient, q.d_center, q.d_angular,
            q.d_start, q.d_ao_shell, q.d_ao_cart, 4, q.n, 1, q.stream);
        double value;
        ATV_CUDA_CHECK(cudaMemcpyAsync(&value, q.d_eri + q.n + q.n * q.n * q.n,
                                       sizeof(value), cudaMemcpyDeviceToHost,
                                       q.stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(q.stream));
        if (weight == 1) {
            EXPECT_EQ(value, 0);
        } else {
            const double exact =
                std::pow(ATV::units::pi, 2.5) / 4 * std::exp(-90.0) * 1e16;
            EXPECT_NEAR(value, exact, exact * 1e-12);
        }
    }
}

TEST(DeviceIntegrals, LaunchEriSpSharesProductsAcrossPartialPairTiles) {
    PrimitiveQuartet storage(0);
    constexpr int shells = 9, n = 25, primitives = 3;
    std::array<double, shells * primitives> alpha{}, coeff{};
    std::array<double, shells * 3> center{};
    std::array<int, shells> angular{};
    std::array<int, shells + 1> start{};
    std::vector<int> owner, cart;
    for (int s = 0; s < shells; ++s) {
        angular[s] = s == 0 ? 0 : 1;
        start[s] = static_cast<int>(owner.size());
        for (int c = 0; c < (angular[s] ? 3 : 1); ++c) {
            owner.push_back(s);
            cart.push_back(c);
        }
        center[3 * s] = 0.13 * s;
        center[3 * s + 1] = 0.31 * (s % 3);
        center[3 * s + 2] = -0.24 * (s % 4);
        alpha[primitives * s] = 0.41 + 0.02 * s;
        alpha[primitives * s + 1] = 1.15 + 0.03 * s;
        coeff[primitives * s] = 0.78;
        coeff[primitives * s + 1] = -0.23;
        alpha[primitives * s + 2] = 0.7;
        coeff[primitives * s + 2] = 0.15;
    }
    start[shells] = n;
    // Screen the tight-tight product of shells 7 and 8.
    alpha[primitives * 7 + 1] = alpha[primitives * 8 + 1] = 500.0;
    double* eri = nullptr;
    std::vector<double> got(n * n * n * n);
    storage.allocate(eri, got.size());
    cuda::scf::internal::EriPairOrder order;
    order.reserve(storage.stream);
    cuda::scf::launch_eri_sp(order, eri, storage.copy(alpha),
                             storage.copy(coeff), storage.copy(center),
                             storage.copy(angular), storage.copy(start),
                             storage.copy(owner), storage.copy(cart), shells, n,
                             primitives, storage.stream);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(got.data(), eri, got.size() * sizeof(double),
                                   cudaMemcpyDeviceToHost, storage.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(storage.stream));
    const auto block = [&](int s) -> cpu::scf::native::ShellBlock {
        return {primitives,
                &alpha[primitives * s],
                &coeff[primitives * s],
                {center[3 * s], center[3 * s + 1], center[3 * s + 2]},
                angular[s],
                angular[s] ? 3 : 1,
                start[s]};
    };
    // 325 AO pairs leave the last ket alone. Include s/s and s/p pairs
    // in the first tile and check the reflected stores in each case.
    for (auto [a, b] :
         {std::pair{0, 0}, std::pair{0, 8}, std::pair{7, 8}, std::pair{8, 8}}) {
        std::array<double, 81> ref{};
        cpu::scf::native::eri_block(block(a), block(b), block(8), block(8),
                                    ref.data());
        int index = 0;
        for (int i = start[a]; i < start[a + 1]; ++i)
            for (int j = start[b]; j < start[b + 1]; ++j)
                for (int k = start[8]; k < n; ++k)
                    for (int l = start[8]; l < n; ++l) {
                        const double value = got[i + n * (j + n * (k + n * l))];
                        EXPECT_NEAR(value, ref[index++], 2e-12);
                        EXPECT_EQ(value, got[l + n * (k + n * (j + n * i))]);
                    }
    }
}

TEST(DeviceIntegrals, LaunchEriSpPreservesScaledAndExceptionalQuartets) {
    for (double separation : {5.0, 1e3, 1e200}) {
        SCOPED_TRACE(separation);
        const bool scaled = separation == 5.0;
        PrimitiveQuartet input(scaled ? 0 : 15);
        cuda::scf::internal::EriPairOrder order;
        order.reserve(input.stream);
        input.alpha.fill(1.0);
        input.coefficient.fill(scaled ? 1e12
                                      : cpu::scf::native::phys_norm_p(1.0));
        input.center.fill(0.0);
        for (int shell = 0; shell < 4; ++shell)
            input.center[shell * 3] = shell % 2 ? separation : -separation;
        ATV_CUDA_CHECK(cudaMemcpyAsync(input.d_alpha, input.alpha.data(),
                                       sizeof(input.alpha),
                                       cudaMemcpyHostToDevice, input.stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(
            input.d_coefficient, input.coefficient.data(),
            sizeof(input.coefficient), cudaMemcpyHostToDevice, input.stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(input.d_center, input.center.data(),
                                       sizeof(input.center),
                                       cudaMemcpyHostToDevice, input.stream));
        cuda::scf::launch_eri_sp(
            order, input.d_eri, input.d_alpha, input.d_coefficient,
            input.d_center, input.d_angular, input.d_start, input.d_ao_shell,
            input.d_ao_cart, 4, input.n, 1, input.stream);
        ATV_CUDA_CHECK(cudaGetLastError());
        // px_A px_B | px_C px_D, with A=C and B=D. Both Gaussian pair
        // factors underflow exactly to zero. At +/-1e3 all E/R values stay
        // finite, and exp(-4e6) times the degree4 polynomial rounds to zero.
        // At +/-1e200 P=Q=0 and T=0 remain finite, but PA*PB=-Inf. The
        // original 0*nonfinite result must survive an exact-zero shortcut.
        const int index =
            input.start[0]
            + input.n
                  * (input.start[1]
                     + input.n * (input.start[2] + input.n * input.start[3]));
        double got = 0;
        ATV_CUDA_CHECK(cudaMemcpyAsync(&got, input.d_eri + index, sizeof(got),
                                       cudaMemcpyDeviceToHost, input.stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
        if (scaled) {
            // Coincident product centers give F0(0)=1. Despite exp(-100)
            // the four contraction coefficients make this ssss term large.
            const double expected =
                std::pow(units::pi, 2.5) / 4 * std::exp(-100.0) * 1e48;
            EXPECT_NEAR(got, expected, 1e-13 * expected);
        } else if (separation == 1e3)
            EXPECT_EQ(got, 0.0);
        else
            EXPECT_FALSE(std::isfinite(got));
    }
}

TEST(DeviceIntegrals, LaunchRhfForcesSpMatchesCpuAtHermiteOrderFive) {
    PrimitiveQuartet input(15);
    const int n = input.n;
    const int component[4] = {0, 1, 2, 0};
    const double weight[4] = {0.7, -0.4, 0.9, 0.3};
    std::vector<double> density(n * n, 0), zero(n * n, 0);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            density[input.start[i] + component[i]
                    + n * (input.start[j] + component[j])] =
                weight[i] * weight[j];
    const std::array<int, 4> atom{0, 1, 2, 3}, nuclear_charge{};
    int* d_atom = input.copy(atom);
    int* d_charge = input.copy(nuclear_charge);
    double* d_W = input.copy(zero);
    double* d_P = input.copy(density);
    double* d_force = nullptr;
    input.allocate(d_force, 12);
    std::array<double, 12> even_force{};
    for (int sign : {1, -1}) {
        std::vector<double> signed_density(density);
        for (double& value : signed_density)
            value *= sign;
        ATV_CUDA_CHECK(cudaMemcpyAsync(d_P, signed_density.data(),
                                       signed_density.size() * sizeof(double),
                                       cudaMemcpyHostToDevice, input.stream));
        cuda::scf::launch_rhf_forces_sp(
            d_force, d_force + 4, d_force + 8, d_P, d_W, input.d_alpha,
            input.d_coefficient, input.d_center, d_atom, input.d_angular,
            input.d_ao_shell, input.d_ao_cart, d_charge, input.d_center, n, 1,
            4, input.stream);
        ATV_CUDA_CHECK(cudaGetLastError());
        std::array<double, 12> got;
        ATV_CUDA_CHECK(cudaMemcpyAsync(got.data(), d_force, sizeof(got),
                                       cudaMemcpyDeviceToHost, input.stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
        // The 1e contribution is odd in P; averaging +/-P isolates the
        // even 2e gradient without adding a special production launcher.
        for (int a = 0; a < 4; ++a)
            for (int axis = 0; axis < 3; ++axis)
                even_force[a * 3 + axis] += 0.5 * got[a + axis * 4];
    }
    std::array<double, 12> gradient{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k)
                for (int l = 0; l < 4; ++l) {
                    const int shell[4] = {i, j, k, l};
                    const auto a = input.block(i), b = input.block(j),
                               c = input.block(k), d = input.block(l);
                    const int index =
                        ((component[i] * 3 + component[j]) * 3 + component[k])
                            * 3
                        + component[l];
                    const double factor =
                        0.25 * weight[i] * weight[j] * weight[k] * weight[l];
                    for (int which = 0; which < 4; ++which) {
                        std::array<double, 3 * 81> derivative{};
                        cpu::scf::native::rys_eri_block_deriv(
                            a, b, c, d, which, derivative.data());
                        for (int axis = 0; axis < 3; ++axis)
                            gradient[shell[which] * 3 + axis] +=
                                factor * derivative[axis * 81 + index];
                    }
                }
    for (int a = 0; a < 4; ++a)
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_NEAR(even_force[a * 3 + axis],
                        -gradient[a * 3 + axis] * units::kHartreeInEv
                            * units::kAngstromInBohr,
                        2e-11)
                << "raised p quartet atom=" << a << " axis=" << axis;
}

#endif // ATV_HAS_HF
