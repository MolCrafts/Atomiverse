// Offline device replay and CPU/device grid benchmark. The point deck
// supplies Gram entries directly, including zero-gradient derivatives.
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/xc/xc_pbe.cuh"
#include "atomiverse/electronic/internal/pbe_libxc722.h"
#include "grid.h"
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>
#include <thrust/device_vector.h>
#include <thrust/universal_vector.h>
#include <vector>

namespace {
using namespace ATV;
using cpu::xc::XCType;
using electronic::internal::PbeSpinValue;
constexpr auto analytic = electronic::PbeEndpoint::Libxc722Analytic;

__global__ void evaluate(const double* input, double* output, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const double a = input[i], b = input[i + n];
    PbeSpinValue exchange;
    const auto total = electronic::internal::pbe_libxc722(
        a, b, input[i + 2 * n], input[i + 3 * n], input[i + 4 * n], &exchange);
    const auto store = [=](double* dst, PbeSpinValue v) {
        dst[i] = (a + b) * v.epsilon;
        dst[i + n] = v.va;
        dst[i + 2 * n] = v.vb;
        dst[i + 3 * n] = v.aa;
        dst[i + 4 * n] = v.ab;
        dst[i + 5 * n] = v.bb;
    };
    store(output, total);
    store(output + 6 * n, exchange);
}

__global__ void seed_grid(double* data, int side, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    spin_grid::seed(data, side, n, i);
}

void grid(double* r, int n, electronic::PbeEndpoint endpoint) {
    ATV::cuda::xc::xc_pbe_spin_grid(
        XCType::PBE, r, r + n, r + 2 * n, r + 3 * n, r + 4 * n, r + 5 * n,
        r + 6 * n, r + 7 * n, r + 8 * n, r + 9 * n, r + 10 * n, n, nullptr,
        ATV::cuda::xc::SpinDensityPolicy::PositivePart, endpoint);
}

void fields() {
    constexpr int n = 8;
    constexpr double pi = std::numbers::pi;
    for (bool signed_field : {true, false}) {
        std::vector<double> r(11 * n);
        for (int i = 0; i < n; ++i) {
            r[i] = .2;
            if (signed_field) {
                r[i + n] = -.01 + .004 * std::cos(pi * i / 4);
                r[i + 5 * n] = -.004 * pi * std::sin(pi * i / 4);
            }
        }
        thrust::device_vector<double> dev(r);
        grid(dev.data().get(), n, analytic);
        thrust::copy(dev.begin(), dev.end(), r.begin());
        double energy = 0, a = 0, b = 0, qa = 0, qb = 0;
        for (int i = 0; i < n; ++i) {
            const double d = -pi * std::sin(pi * i / 4);
            energy += .2 * r[i + 10 * n];
            a += r[i + 8 * n];
            b += r[i + 9 * n];
            qa += d * r[i + 2 * n];
            qb += d * r[i + 5 * n];
        }
        std::cout << (signed_field ? "signed" : "kink") << ' ' << energy / n
                  << ' ' << a / n << ' ' << qa / n << ' ' << b / n << ' '
                  << qb / n << '\n';
    }
}

void benchmark(int side) {
    using clock = std::chrono::steady_clock;
    const auto setup = clock::now();
    const int n = side * side * side;
    thrust::universal_host_pinned_vector<double> input(8ULL * n),
        output(9ULL * n);
    auto* data = thrust::raw_pointer_cast(input.data());
    auto* fields = thrust::raw_pointer_cast(output.data());
    thrust::device_vector<double> device(11ULL * n);
    auto* r = device.data().get();
    std::vector<double> result(9ULL * n);
    const auto elapsed = [](auto start) {
        return std::chrono::duration<double>(clock::now() - start).count();
    };
    seed_grid<<<ATV::cuda::grid_size(n), ATV::cuda::kDefaultBlock>>>(r, side,
                                                                     n);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(data, r, 8ULL * n * sizeof(double),
                                   cudaMemcpyDeviceToHost, nullptr));
    ATV_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    std::cout << "{\"setup_s\":" << elapsed(setup) << "}" << std::endl;
    cudaEvent_t begin, end;
    ATV_CUDA_CHECK(cudaEventCreate(&begin));
    ATV_CUDA_CHECK(cudaEventCreate(&end));
    for (auto endpoint : {electronic::PbeEndpoint::Native, analytic}) {
        for (int trial = 0; trial < 5; ++trial) {
            auto start = clock::now();
            spin_grid::cpu(data, result.data(), n, endpoint);
            double cpu = elapsed(start);
            start = clock::now();
            ATV_CUDA_CHECK(cudaMemcpyAsync(r, data, 8ULL * n * sizeof(double),
                                           cudaMemcpyHostToDevice, nullptr));
            ATV_CUDA_CHECK(cudaEventRecord(begin));
            grid(r, n, endpoint);
            ATV_CUDA_CHECK(cudaEventRecord(end));
            ATV_CUDA_CHECK(cudaMemcpyAsync(fields, r + 2 * n,
                                           output.size() * sizeof(double),
                                           cudaMemcpyDeviceToHost, nullptr));
            ATV_CUDA_CHECK(cudaStreamSynchronize(nullptr));
            double total = elapsed(start);
            float milliseconds;
            ATV_CUDA_CHECK(cudaEventElapsedTime(&milliseconds, begin, end));
            double gpu = milliseconds * .001;
            std::cout << "{\"side\":" << side
                      << ",\"analytic\":" << (endpoint == analytic)
                      << ",\"trial\":" << trial << ",\"cpu_s\":" << cpu
                      << ",\"resident_s\":" << gpu << ",\"total_s\":" << total
                      << "}" << std::endl;
            for (int i = 0; i < n; ++i) {
                spin_grid::check(fields[8 * n + i], result[i]);
                for (int k = 0; k < 2; ++k)
                    spin_grid::check(fields[(6 + k) * n + i],
                                     result[(1 + k) * n + i]);
                for (int k = 0; k < 6; ++k)
                    spin_grid::check(fields[k * n + i],
                                     result[(3 + k) * n + i]);
            }
        }
    }
    ATV_CUDA_CHECK(cudaEventDestroy(begin));
    ATV_CUDA_CHECK(cudaEventDestroy(end));
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2) {
        int side = std::stoi(argv[1]);
        if (side <= 0 || side > 512)
            return 2;
        benchmark(side);
        return 0;
    }
    std::array<std::vector<double>, 5> inputs;
    std::vector<std::string> labels;
    std::string name;
    while (std::cin >> name) {
        for (auto& channel : inputs) {
            double value;
            if (!(std::cin >> value))
                return 1;
            channel.push_back(value);
        }
        labels.push_back(name);
    }
    if (labels.empty() || !std::cin.eof())
        return 1;
    const int n = labels.size();
    thrust::device_vector<double> input(5 * n), output(12 * n);
    for (int k = 0; k < 5; ++k)
        thrust::copy(inputs[k].begin(), inputs[k].end(), input.begin() + k * n);
    evaluate<<<ATV::cuda::grid_size(n), ATV::cuda::kDefaultBlock>>>(
        input.data().get(), output.data().get(), n);
    ATV_CUDA_CHECK(cudaGetLastError());
    std::vector<double> values(output.size());
    thrust::copy(output.begin(), output.end(), values.begin());
    std::cout << std::setprecision(17) << "policy analytic\n";
    for (int i = 0; i < n; ++i) {
        std::cout << labels[i];
        for (int k = 0; k < 12; ++k)
            std::cout << ' ' << values[i + k * n];
        std::cout << '\n';
    }
    fields();
    auto raw = cpu::xc::evaluate_xc(XCType::PBE, .2, -.01);
    auto flat = cpu::xc::evaluate_xc(XCType::PBE, .2, 0.);
    std::cout << "raw " << raw.vrho_beta << ' '
              << (flat.energy_density - raw.energy_density) / .01 << '\n';
    return !std::cout;
}
