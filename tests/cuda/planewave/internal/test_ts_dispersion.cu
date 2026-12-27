#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/planewave/internal/ts_dispersion.cuh"
#include <gtest/gtest.h>
#include <numbers>
using namespace ATV;
TEST(TsDispersion, EvaluateMatchesHostUnderShear) {
    cpu::Frame frame(2);
    auto h = Mat3::cubic(4);
    h(0, 1) = .7;
    frame.box.set_cell(h);
    using namespace cpu::pw::internal;
    PWSetup setup;
    setup.gv0.nx = setup.gv0.ny = setup.gv0.nz = 33;
    auto nc = std::make_shared<NcPotentialData>();
    nc->atomic_number = 14;
    for (int i = 0; i <= 48; ++i) {
        double r = i * .125;
        nc->r.push_back(r);
        nc->rab.push_back(.125);
        nc->rho_atom.push_back(4 * std::numbers::pi * r * r * std::exp(-r));
    }
    setup.ions.species.push_back(nc);
    setup.ions.atom_species = {0, 0};
    setup.ions.vol_bohr = 432;
    setup.ions.positions = {{.5, 2, .3}, {3.75, 3, 1.8}};
    std::vector<AccReal> density((33 * 33 * 33));
    for (int i = 0; i < (33 * 33 * 33); ++i)
        density[i] = .018 + .001 * std::sin(i);
    TsDispersion ref(frame, setup, 1e-9);
    cpu::pw::PWResult expected, actual, expected_scaled, scaled;
    ref.evaluate(density, expected);
    cudaStream_t stream;
    ATV_CUDA_CHECK(cudaStreamCreate(&stream));
    {
        cuda::pw::internal::TsDispersion ts(frame, setup, 1e-9, stream);
        double *rho, *forces, *virial;
        ATV_CUDA_CHECK(cudaMalloc(&rho, (33 * 33 * 33) * sizeof(double)));
        ATV_CUDA_CHECK(cudaMalloc(&forces, 6 * sizeof(double)));
        ATV_CUDA_CHECK(cudaMalloc(&virial, 9 * sizeof(double)));
        std::vector<double> input(density.begin(), density.end());
        ATV_CUDA_CHECK(cudaMemcpy(rho, input.data(),
                                  (33 * 33 * 33) * sizeof(double),
                                  cudaMemcpyHostToDevice));
        ATV_CUDA_CHECK(cudaMemsetAsync(forces, 0, 6 * sizeof(double), stream));
        ATV_CUDA_CHECK(cudaMemsetAsync(virial, 0, 9 * sizeof(double), stream));
        cudaGraph_t graph;
        ATV_CUDA_CHECK(cudaGraphCreate(&graph, 0));
        ATV_CUDA_CHECK(
            cudaStreamBeginCaptureToGraph(stream, graph, nullptr, nullptr, 0,
                                          cudaStreamCaptureModeThreadLocal));
        ts.evaluate(rho);
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        cudaGraphExec_t exec;
        ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));
        ts.add_derivatives(forces, virial);
        ts.stage();
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        ts.publish(actual);
        double f[6], v[9];
        ATV_CUDA_CHECK(
            cudaMemcpy(f, forces, sizeof(f), cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(
            cudaMemcpy(v, virial, sizeof(v), cudaMemcpyDeviceToHost));
        // Reuse the captured graph with larger radii, then a zero volume.
        for (auto& x : density)
            x *= 8;
        TsDispersion second(frame, setup, 1e-9);
        second.evaluate(density, expected_scaled);
        input.assign(density.begin(), density.end());
        ATV_CUDA_CHECK(cudaMemcpy(rho, input.data(),
                                  input.size() * sizeof(double),
                                  cudaMemcpyHostToDevice));
        ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));
        ts.stage();
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        ts.publish(scaled);
        EXPECT_NEAR(scaled.ts_energy_ha, expected_scaled.ts_energy_ha,
                    1e-9 * std::abs(expected_scaled.ts_energy_ha));
        ATV_CUDA_CHECK(
            cudaMemsetAsync(rho, 0, input.size() * sizeof(double), stream));
        ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));
        double delta;
        ATV_CUDA_CHECK(cudaMemcpyAsync(&delta, ts.correction(), sizeof(double),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        EXPECT_TRUE(std::isnan(delta));
        ATV_CUDA_CHECK(cudaGraphExecDestroy(exec));
        ATV_CUDA_CHECK(cudaGraphDestroy(graph));
        ATV_CUDA_CHECK(cudaFree(rho));
        ATV_CUDA_CHECK(cudaFree(forces));
        ATV_CUDA_CHECK(cudaFree(virial));
        auto check = [](double x, double y) {
            EXPECT_NEAR(x, y, 1e-9 * std::abs(y));
        };
        check(actual.ts_energy_ha, expected.ts_energy_ha);
        constexpr int index[] = {0, 4, 8, 1, 2, 5};
        for (int i = 0; i < 2; ++i) {
            check(scaled.ts_volumes[i], expected_scaled.ts_volumes[i]);
            check(scaled.ts_ratios[i], expected_scaled.ts_ratios[i]);
            check(actual.ts_volumes[i], expected.ts_volumes[i]);
            check(actual.ts_ratios[i], expected.ts_ratios[i]);
            for (int k = 0; k < 3; ++k)
                check(f[3 * i + k],
                      .5
                          * (ref.term.forces_ha_bohr[i][k]
                             - ref.term.forces_ha_bohr[1 - i][k]));
        }
        for (int k = 0; k < 6; ++k)
            check(v[index[k]], ref.term.virial_ha[k]);
    }
    ATV_CUDA_CHECK(cudaStreamDestroy(stream));
}
