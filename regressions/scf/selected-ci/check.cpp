#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/post_hf.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/selected_ci.h"
#ifdef __CUDACC__
#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/selected_ci.cuh"
#include <chrono>
#endif
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>

int main() {
    using namespace ATV;
    using namespace ATV::cpu::scf;
    int n;
    double select, prune;
    while (std::cin >> n >> select >> prune) {
        cpu::Frame frame(n);
        frame.box = cpu::Box::cubic(40.);
        for (int i = 0; i < n; ++i) {
            frame.span(kAtom_atomic_number)[i] = 1;
            frame.span(kAtom_mass)[i] = 1.008;
            std::cin >> frame.span(kAtom_x)[i] >> frame.span(kAtom_y)[i]
                >> frame.span(kAtom_z)[i];
        }
        RHF hf{BasisSet::STO3G, 0, 1e-12};
        SelectedCI ci{hf};
        ci.select_cutoff = select;
        ci.ci_coeff_cutoff = prune;
#ifdef __CUDACC__
        ATV::cuda::scf::RHF device_hf{BasisSet::STO3G, 0, 1e-12};
        ATV::cuda::scf::SelectedCI device_ci{device_hf};
        device_ci.select_cutoff = select;
        device_ci.ci_coeff_cutoff = prune;
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        const auto cpu_result = ci.run(frame);
        auto middle = Clock::now();
        const auto r = device_ci.run(frame);
        auto end = Clock::now();
        std::cerr << std::setprecision(17) << "TIMING " << n << " " << select
                  << " "
                  << std::chrono::duration<double>(middle - start).count()
                  << " " << std::chrono::duration<double>(end - middle).count()
                  << " " << cpu_result.e_tot << " " << r.e_tot << std::endl;
        if (std::abs(cpu_result.e_tot - r.e_tot)
                > 1e-9 * std::abs(cpu_result.e_tot)
            || !std::ranges::equal(r.alpha(), cpu_result.alpha())
            || !std::ranges::equal(r.beta(), cpu_result.beta())
            || std::abs(cpu_result.e_corr + hf.energy() - cpu_result.e_tot)
                   > 1e-12
            || std::abs(r.e_corr + device_hf.energy() - r.e_tot) > 1e-12)
            return 3;
#else
        const auto r = ci.run(frame);
        if (std::abs(r.e_corr + hf.energy() - r.e_tot) > 1e-12)
            return 1;
#endif
        if (std::abs(frame.meta.get(kEnergy) - r.e_tot * units::kHartreeInEv)
                > 1e-11
            || frame.meta.get(kEnergyElectronic) != frame.meta.get(kEnergy)
            || !r.converged || r.residual > 1e-6)
            return 1;
        // Independent diagnostics after the public call, never passed to CI.
        xt::xtensor<double, 2> c =
            hf.determinant().coefficients(SlaterDeterminant::Spin::alpha);
#ifdef __CUDACC__
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                c(i, j) = device_ci.orbitals()[j * n + i];
#endif
        const cpu::scf::internal::IntegralWorkspace integrals(
            frame, BasisSet::STO3G, 0, true);
        const auto h = mo_hcore(integrals.Hcore, c, n);
        const auto g = ao2mo_full(integrals.ERI, c, n);
        std::cout << std::setprecision(17) << "SCI " << r.e_tot << " "
                  << r.residual << " " << r.macrocycles << " " << r.matvecs
                  << " " << r.alpha().size() << " " << r.beta().size();
        for (auto a : r.alpha())
            std::cout << " " << a;
        for (auto b : r.beta())
            std::cout << " " << b;
        for (auto x : r.coefficients())
            std::cout << " " << x;
        for (auto x : c)
            std::cout << " " << x;
        for (auto x : integrals.S)
            std::cout << " " << x;
        for (auto x : h)
            std::cout << " " << x;
        for (auto x : g)
            std::cout << " " << x;
        std::cout << std::endl;
        if (n == 2 && select == 0) {
            if (std::abs(FCI<RHF>{hf}.run(frame).e_fci - r.e_tot) > 1e-12)
                return 2;
#ifndef __CUDACC__
            hf.d4 = true;
            const auto corrected = ci.run(frame);
            if (!(std::abs(hf.energy_disp()) > 1e-12
                  && std::abs(corrected.e_tot - r.e_tot - hf.energy_disp())
                         < 1e-12
                  && std::abs(corrected.e_corr - r.e_corr) < 1e-12
                  && std::abs(frame.meta.get(kEnergy)
                              - corrected.e_tot * units::kHartreeInEv)
                         < 1e-11
                  && frame.meta.get(kEnergyElectronic)
                         == frame.meta.get(kEnergy)))
                return 4;
#endif
        }
    }
}
