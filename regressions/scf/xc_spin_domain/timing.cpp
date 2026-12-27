// Offline comparison only. Each worker owns its two LibXC handles and batches.
#include "grid.h"
#include <chrono>
#include <iostream>
#include <omp.h>
#include <vector>
#include <xc.h>
#include <xc_funcs.h>

int main(int argc, char** argv) {
    using clock = std::chrono::steady_clock;
    const auto setup = clock::now();
    const int side = argc == 2 ? std::stoi(argv[1]) : 0;
    if (side <= 0 || side > 512)
        return 2;
    const int n = side * side * side;
    std::vector<double> data(8ULL * n), cpu(9ULL * n), ref(9ULL * n);
    std::vector<xc_func_type> x(omp_get_max_threads()), c(x.size());
    for (size_t j = 0; j < x.size(); ++j)
        if (xc_func_init(&x[j], XC_GGA_X_PBE, XC_POLARIZED)
            || xc_func_init(&c[j], XC_GGA_C_PBE, XC_POLARIZED))
            return 1;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i)
        spin_grid::seed(data.data(), side, n, i);
    const auto elapsed = [](auto start) {
        return std::chrono::duration<double>(clock::now() - start).count();
    };
    std::cout << "{\"setup_s\":" << elapsed(setup)
              << ",\"threads\":" << x.size() << "}" << std::endl;
    for (int trial = 0; trial < 5; ++trial) {
        auto start = clock::now();
        spin_grid::cpu(data.data(), cpu.data(), n,
                       ATV::electronic::PbeEndpoint::Libxc722Analytic);
        double host = elapsed(start);
        start = clock::now();
        constexpr int batch = 512;
#pragma omp parallel for schedule(static)
        for (int base = 0; base < n; base += batch) {
            int count = std::min(batch, n - base), id = omp_get_thread_num();
            double rho[2 * batch], sigma[3 * batch], ex[batch], ec[batch],
                vx[2 * batch], vc[2 * batch], sx[3 * batch], sc[3 * batch];
            for (int j = 0; j < count; ++j) {
                int i = base + j;
                rho[2 * j] = std::max(0., data[i]);
                rho[2 * j + 1] = std::max(0., data[i + n]);
                double aa = 0, ab = 0, bb = 0;
                for (int k = 2; k < 5; ++k) {
                    double a = data[i + k * n], b = data[i + (k + 3) * n];
                    aa += a * a;
                    ab += a * b;
                    bb += b * b;
                }
                sigma[3 * j] = aa;
                sigma[3 * j + 1] = ab;
                sigma[3 * j + 2] = bb;
            }
            xc_gga_exc_vxc(&x[id], count, rho, sigma, ex, vx, sx);
            xc_gga_exc_vxc(&c[id], count, rho, sigma, ec, vc, sc);
            for (int j = 0; j < count; ++j) {
                int i = base + j;
                ref[i] = ex[j] + ec[j];
                for (int k = 0; k < 2; ++k)
                    ref[i + (1 + k) * n] =
                        rho[2 * j + k] > 0 ? vx[2 * j + k] + vc[2 * j + k] : 0.;
                double aa = sx[3 * j] + sc[3 * j],
                       ab = sx[3 * j + 1] + sc[3 * j + 1],
                       bb = sx[3 * j + 2] + sc[3 * j + 2];
                for (int k = 2; k < 5; ++k) {
                    double a = data[i + k * n], b = data[i + (k + 3) * n];
                    ref[i + (k + 1) * n] = 2 * aa * a + ab * b;
                    ref[i + (k + 4) * n] = 2 * bb * b + ab * a;
                }
            }
        }
        std::cout << "{\"libxc\":\"" << xc_version_string()
                  << "\",\"side\":" << side << ",\"trial\":" << trial
                  << ",\"t_s\":" << host << ",\"t_oracle_s\":" << elapsed(start)
                  << "}" << std::endl;
        for (size_t i = 0; i < cpu.size(); ++i)
            if (!(std::abs(cpu[i] - ref[i])
                  <= 1e-12 * std::max(1., std::abs(ref[i]))))
                throw std::runtime_error("LibXC grid mismatch");
    }
    for (size_t j = 0; j < x.size(); ++j) {
        xc_func_end(&x[j]);
        xc_func_end(&c[j]);
    }
}
