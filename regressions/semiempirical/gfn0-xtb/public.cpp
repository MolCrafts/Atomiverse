// Standalone GFN0 public-driver comparison. See REFERENCE.md for pin format.
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"

#ifdef __CUDACC__

#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/semiempirical/gfn0.cuh"
#endif

using namespace ATV;

namespace {
constexpr double ev = 27.211386245988;
constexpr double bohr = 0.52917726;
struct Atom {
    double q;
    std::array<double, 3> gradient;
};

bool compare(const std::filesystem::path& dir) {
    std::ifstream xyz(dir / "mol.xyz"), pin(dir / "xtb-6.8.0.pin");
    std::string program, version, name, line;
    int n, count, charge;
    double energy;
    if (!(xyz >> n)
        || !(pin >> program >> version >> name >> count >> charge >> energy)
        || n <= 0 || n != count || name != dir.filename() || program != "xtb"
        || version != "6.8.0")
        throw std::runtime_error("Invalid geometry or pin in " + dir.string());
    std::getline(xyz, line);
    std::getline(xyz, line);
    cpu::Frame input(n);
    input.box = cpu::Box::cubic(30);
    const std::map<std::string, int> z{{"H", 1}, {"C", 6}, {"N", 7}, {"O", 8}};
    std::vector<Atom> atoms(n);
    for (int i = 0; i < n; ++i) {
        std::string symbol, expected;
        auto& a = atoms[i];
        if (!(xyz >> symbol >> input.span(kAtom_x)[i] >> input.span(kAtom_y)[i]
              >> input.span(kAtom_z)[i])
            || !(pin >> expected >> a.q >> a.gradient[0] >> a.gradient[1]
                 >> a.gradient[2])
            || symbol != expected)
            throw std::runtime_error("Invalid atom in " + name);
        input.span(kAtom_atomic_number)[i] = z.at(symbol);
        input.span(kAtom_tag)[i] = i + 1;
    }
    bool passed = true;

    const double x = input.span(kAtom_x)[0];
    enum class Mode { method_off, driver_off, forces_on };
    for (auto mode : {Mode::method_off, Mode::forces_on, Mode::driver_off}) {
#ifndef __CUDACC__
        if (mode == Mode::driver_off)
            continue;
#endif
        const bool forces = mode == Mode::forces_on;
        cpu::Frame current(input);
        cpu::Evaluate eval;
        eval.set_units("metal");
        cpu::semiempirical::GFN0 method(charge);
        method.with_forces = forces;
        eval.on(evaluate::Phase::evaluate).add(std::move(method));
        eval.build();
        auto validate = [&](cpu::Frame& frame, double displaced) {
            bool ok = true;
            const double result = frame.meta.get(kEnergy);
            double sum = 0, maxq = 0, maxf = 0;
            std::array<double, 3> net{};
            ok &= std::isfinite(displaced) && displaced != result
                  && std::abs(result - energy * ev) <= 1e-3;
            if (name == "ch3oh_gfn0")
                ok &= std::abs(result + 7.597234498685 * ev) <= 1e-3;
            if (name == "h2o_gfn0_offeq_grad") {
                ok &= std::abs(result + 4.366816412151 * ev) <= 1e-3;
                if (forces)
                    ok &= std::abs(frame.span(kAtom_fx)[0] - 0.017871801258)
                              <= 1e-4
                          && std::abs(frame.span(kAtom_fy)[1] + 0.176998634239)
                                 <= 1e-4;
            }
            for (int i = 0; i < n; ++i) {
                const double q = frame.span(kAtom_charge)[i];
                sum += q;
                const double dq = std::abs(q - atoms[i].q);
                ok &= dq <= 1e-7;
                maxq = std::max(maxq, dq);
                int k = 0;
                std::cout << name << " atom " << i + 1 << " q " << q << " F";
                for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz}) {
                    const double value = frame.span(key)[i];
                    std::cout << ' ' << value;
                    net[k] += value;
                    const double df = std::abs(
                        value
                        + (forces ? atoms[i].gradient[k] * ev / bohr : 0));
                    ok &= df <= (forces ? 1e-4 : 0);
                    maxf = std::max(maxf, df);
                    ++k;
                }
                std::cout << '\n';
            }
            ok &= std::abs(sum - charge) <= 1e-10;
            for (double v : net)
                ok &= std::abs(v) <= 1e-9;
            std::cout << "xtb " << version << ' ' << name << " forces "
                      << forces << " E " << result << " dE "
                      << result - energy * ev << " max_dq " << maxq
                      << " max_dF " << maxf << " ok " << ok << '\n';
            return ok;
        };
        auto run = [n](auto& driver, cpu::Frame& frame) {
            auto q = frame.span(kAtom_charge);
            std::fill_n(q.data(), n, 99.0);
            driver.run(frame);
        };
#ifdef __CUDACC__
        // A driver with force retrieval disabled preserves the input columns.
        cpu::Frame gpu_frame(input);
        const bool request = mode != Mode::driver_off;
        ATV::cuda::Evaluate gpu(request, false);
        gpu.set_units("metal");
        ATV::cuda::semiempirical::GFN0 gpu_method(charge);
        gpu_method.with_forces = mode != Mode::method_off;
        gpu.on(evaluate::Phase::evaluate).add(std::move(gpu_method));
        gpu.build();
        bool same = true;
        double displaced = 0, gpu_displaced = 0;
        std::array<double, 3> residual{};
        for (int step = 0; step < 4; ++step) {
            const int phase = step % 2;
            gpu_frame.span(kAtom_x)[0] = current.span(kAtom_x)[0] =
                phase == 0 ? x + 0.05 : x;
            run(eval, current);
            run(gpu, gpu_frame);
            auto check = [&](int field, const char* label, int i, double ref,
                             double value) {
                residual[field] =
                    std::max(residual[field], std::abs(value - ref));
                if (std::abs(value - ref) <= 1e-12 + 1e-9 * std::abs(ref))
                    return;
                same = false;
                std::cerr << std::setprecision(16) << name << " step " << step
                          << ' ' << label << '[' << i << "] CPU " << ref
                          << " CUDA " << value << '\n';
            };
            check(0, "energy", 0, current.meta.get(kEnergy),
                  gpu_frame.meta.get(kEnergy));
            for (int i = 0; i < n; ++i) {
                check(1, "charge", i, current.span(kAtom_charge)[i],
                      gpu_frame.span(kAtom_charge)[i]);
                int axis = 0;
                for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                    check(2, "force", i * 3 + axis++, current.span(key)[i],
                          gpu_frame.span(key)[i]);
            }
            if (phase == 0) {
                double sum = 0;
                for (int i = 0; i < n; ++i)
                    sum += current.span(kAtom_charge)[i];
                same &= std::abs(sum - charge) <= 1e-10;
                displaced = current.meta.get(kEnergy);
                gpu_displaced = gpu_frame.meta.get(kEnergy);
            } else {
                same &= validate(current, displaced);
                same &= validate(gpu_frame, gpu_displaced);
            }
        }
        passed &= same;
        std::cout << R"({"case":")" << name << R"(","forces":)" << forces
                  << R"(,"driver_forces":)" << request << R"(,"max_abs":[)"
                  << residual[0] << ',' << residual[1] << ',' << residual[2]
                  << R"(],"ok":)" << (same ? "true" : "false") << "}\n";
#else
        current.span(kAtom_x)[0] = x + 0.05;
        run(eval, current);
        const double displaced = current.meta.get(kEnergy);
        current.span(kAtom_x)[0] = x;
        run(eval, current);
        passed &= validate(current, displaced);
#endif
    }
    return passed;
}
} // namespace

int main(int argc, char** argv) {
    std::cout << std::setprecision(16);
    bool ok = argc > 1;
    for (int i = 1; i < argc; ++i)
        ok &= compare(argv[i]);
    return ok ? 0 : 1;
}
