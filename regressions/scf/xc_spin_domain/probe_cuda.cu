// Offline device replay and CPU/device grid benchmark. The point deck
// supplies Gram entries directly, including zero-gradient derivatives.
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/xc/xc_pbe.cuh"
#include "atomiverse/electronic/internal/pbe_libxc722.h"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>
#include <thrust/device_vector.h>
#include <vector>

namespace {
using namespace ATV;
using cpu::xc::XCType;
using electronic::internal::PbeSpinValue;
constexpr auto analytic = electronic::PbeEndpoint::Libxc722Analytic;

struct Point {
    double a, b, aa, ab, bb;
    PbeSpinValue total, exchange;
};

__global__ void evaluate(Point* points, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    auto& p = points[i];
    p.total = electronic::internal::pbe_libxc722(p.a, p.b, p.aa, p.ab, p.bb,
                                                 &p.exchange);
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
    const int n = side * side * side;
    std::vector<double> data(11ULL * n);
    thrust::device_vector<double> device(data.size());
    auto* r = device.data().get();
    std::vector<double> result(9ULL * n);
    std::vector<double> flux(6ULL * n);
    const auto elapsed = [](auto start) {
        return std::chrono::duration<double>(clock::now() - start).count();
    };
#pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        const double x = (i % side + .5) / side;
        data[i] = x < .12 ? 1e-13 : .2 * x;
        data[i + n] = x < .4 ? 0 : .07 * x;
        for (int k = 2; k < 8; ++k)
            data[i + k * n] =
                ((i * k) % 37 - 18) * .01 * data[i + (k >= 5 ? n : 0)];
    }
    for (auto endpoint : {electronic::PbeEndpoint::Native, analytic}) {
        for (int trial = 0; trial < 3; ++trial) {
            auto start = clock::now();
#pragma omp parallel for
            for (int i = 0; i < n; ++i) {
                double aa = 0, ab = 0, bb = 0;
                for (int k = 2; k < 5; ++k) {
                    double a = data[i + k * n], b = data[i + (k + 3) * n];
                    aa += a * a;
                    ab += a * b;
                    bb += b * b;
                }
                double a = data[i], b = data[i + n];
                auto v = cpu::xc::evaluate_xc(XCType::PBE, a, b, aa, ab, bb,
                                              endpoint);
                result[i] = v.energy_density / (a + b);
                result[i + n] = v.vrho_alpha;
                result[i + 2 * n] = b > 0 ? v.vrho_beta : 0;
                for (int k = 2; k < 5; ++k) {
                    double ga = data[i + k * n], gb = data[i + (k + 3) * n];
                    result[i + (k + 1) * n] =
                        2 * v.vsigma_aa * ga + v.vsigma_ab * gb;
                    result[i + (k + 4) * n] =
                        2 * v.vsigma_bb * gb + v.vsigma_ab * ga;
                }
            }
            double cpu = elapsed(start);
            start = clock::now();
            ATV_CUDA_CHECK(cudaMemcpy(r, data.data(), 8ULL * n * sizeof(double),
                                      cudaMemcpyHostToDevice));
            auto resident = clock::now();
            grid(r, n, endpoint);
            ATV_CUDA_CHECK(cudaDeviceSynchronize());
            double gpu = elapsed(resident);
            ATV_CUDA_CHECK(cudaMemcpy(data.data() + 8 * n, r + 8 * n,
                                      3ULL * n * sizeof(double),
                                      cudaMemcpyDeviceToHost));
            ATV_CUDA_CHECK(cudaMemcpy(flux.data(), r + 2 * n,
                                      flux.size() * sizeof(double),
                                      cudaMemcpyDeviceToHost));
            double total = elapsed(start);
            std::cout << "{\"side\":" << side
                      << ",\"analytic\":" << (endpoint == analytic)
                      << ",\"trial\":" << trial << ",\"cpu_s\":" << cpu
                      << ",\"resident_s\":" << gpu << ",\"total_s\":" << total
                      << "}\n";
            if (std::abs(data[10 * n + n / 2] - result[n / 2]) > 1e-12)
                throw std::runtime_error("grid mismatch");
        }
    }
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
    std::vector<Point> points;
    std::vector<std::string> labels;
    std::string name;
    while (std::cin >> name) {
        Point p{};
        if (!(std::cin >> p.a >> p.b >> p.aa >> p.ab >> p.bb))
            return 1;
        labels.push_back(name);
        points.push_back(p);
    }
    if (points.empty() || !std::cin.eof())
        return 1;
    thrust::device_vector<Point> device(points);
    evaluate<<<(points.size() + 127) / 128, 128>>>(device.data().get(),
                                                   points.size());
    ATV_CUDA_CHECK(cudaGetLastError());
    thrust::copy(device.begin(), device.end(), points.begin());
    std::cout << std::setprecision(17) << "policy analytic\n";
    for (size_t i = 0; i < points.size(); ++i) {
        auto& p = points[i];
        std::cout << labels[i];
        for (auto v : {p.total, p.exchange})
            std::cout << ' ' << (p.a + p.b) * v.epsilon << ' ' << v.va << ' '
                      << v.vb << ' ' << v.aa << ' ' << v.ab << ' ' << v.bb;
        std::cout << '\n';
    }
    fields();
    auto raw = cpu::xc::evaluate_xc(XCType::PBE, .2, -.01);
    auto flat = cpu::xc::evaluate_xc(XCType::PBE, .2, 0.);
    std::cout << "raw " << raw.vrho_beta << ' '
              << (flat.energy_density - raw.energy_density) / .01 << '\n';
    return !std::cout;
}
