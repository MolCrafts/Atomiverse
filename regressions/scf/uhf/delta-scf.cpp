/// @brief Standalone STO-3G public client for the PySCF pins in REFERENCE.md.
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/uhf.h"

#include "atomiverse/cpu/units/frame.h"

#ifdef __CUDACC__
#include "atomiverse/cuda/scf/uhf.cuh"
#endif
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>

int main() {
    using namespace ATV;
    using namespace cpu::scf;
    using Spin = SlaterDeterminant::Spin;
    std::cout << std::setprecision(17);
    for (int from : {6, 4, 3}) {
        const bool n2 = from == 6;
        const int count = n2 ? 7 : 5;
        cpu::Frame frame(n2 ? 2 : 3);
        units::annotate(frame, "electronic");
        frame.box = cpu::Box::cubic(20);
        for (int i = 0; i < (n2 ? 2 : 3); ++i) {
            frame.span(kAtom_atomic_number)[i] = n2 ? 7 : (i ? 1 : 8);
            frame.span(kAtom_x)[i] = 0;
            frame.span(kAtom_y)[i] = n2 || !i ? 0 : (i == 1 ? 0.7572 : -0.7572);
            frame.span(kAtom_z)[i] = n2 ? i * 1.0977 : (i ? -0.4692 : 0.1173);
        }
#ifdef __CUDACC__
        ATV::cuda::scf::UHF device{BasisSet::STO3G, count, count, 0,
                                   1e-12,           200};
#endif
        UHF method{BasisSet::STO3G, count, count, 0, 1e-12, 200};
        for (auto style : {MomStyle::IMOM, MomStyle::MOM}) {
            auto measure = [&](auto& solver, const char* backend) {
                auto start = std::chrono::steady_clock::now();
                auto result = solver.delta_scf(frame, from, count, style);
                std::chrono::duration<double> elapsed =
                    std::chrono::steady_clock::now() - start;
                std::cerr << "time " << backend << ' ' << from << ' '
                          << (style == MomStyle::MOM ? "mom" : "imom") << ' '
                          << elapsed.count() << std::endl;
                return result;
            };
            auto result = measure(method, "cpu");
            if (!method.has_result() || !result.converged || !method.converged()
                || method.mom != MomStyle::Off)
                return 1;
#ifdef __CUDACC__
            const auto cpu_result = result;
            const auto original = frame;
            result = measure(device, "cuda");
            for (int i = 0; i < (n2 ? 2 : 3); ++i)
                if (original.span(kAtom_x)[i] != frame.span(kAtom_x)[i]
                    || original.span(kAtom_y)[i] != frame.span(kAtom_y)[i]
                    || original.span(kAtom_z)[i] != frame.span(kAtom_z)[i])
                    return 7;
            if (!device.last_scf_on_device() || !result.converged
                || !device.converged()
                || device.iterations() != result.iterations
                || device.energy() != result.e_excited)
                return 5;
            std::cerr << "parity " << from << ' ' << std::setprecision(17)
                      << result.e_ground - cpu_result.e_ground << ' '
                      << result.e_excited - cpu_result.e_excited << ' '
                      << result.delta_e_ev - cpu_result.delta_e_ev << std::endl;
            if (!(std::abs(result.e_ground - cpu_result.e_ground)
                      <= 1e-9 * std::abs(cpu_result.e_ground)
                  && std::abs(result.e_excited - cpu_result.e_excited)
                         <= 1e-9 * std::abs(cpu_result.e_excited)
                  && std::abs(result.delta_e_ev - cpu_result.delta_e_ev)
                         <= 1e-9 * std::abs(cpu_result.delta_e_ev)))
                return 6;
            auto& solver = device;
#else
            auto& solver = method;
#endif
            const auto frame_energy = frame.meta.get(kEnergy);
            const auto electronic = frame.meta.get(kEnergyElectronic);
            const auto& det = solver.determinant();
            std::cout << "delta " << from << ' '
                      << (style == MomStyle::MOM ? "mom" : "imom") << ' '
                      << result.e_ground << ' ' << result.e_excited << ' '
                      << result.delta_e_ev << ' ' << frame.meta.get(kEnergy)
                      << ' ' << frame.meta.get(kEnergyElectronic) << ' '
                      << det.spin_contamination() << ' ' << result.iterations;
            for (auto spin : {Spin::alpha, Spin::beta}) {
                for (double f : det.occupations(spin))
                    std::cout << ' ' << f;
                for (double p : det.density(spin))
                    std::cout << ' ' << p;
            }
            std::cout << std::endl;
            auto converted = units::convert(frame, "real");
            converted.meta.get(kEnergy) =
                converted.meta.get(kEnergyElectronic) = 0;
            solver.delta_scf(converted, from, count, style);
            auto restored = units::convert(converted, "electronic");
            if (!(std::abs(restored.meta.get(kEnergy) - frame_energy) < 1e-8
                  && std::abs(restored.meta.get(kEnergyElectronic) - electronic)
                         < 1e-8))
                return 2;
            try {
                solver.delta_scf(frame, from, from, style);
                return 3;
            } catch (const std::invalid_argument&) {
#ifdef __CUDACC__
                if (device.converged()
#else
                if (method.has_result() || method.mom != MomStyle::Off
#endif
                    || frame.meta.get(kEnergy) != frame_energy
                    || frame.meta.get(kEnergyElectronic) != electronic)
                    return 4;
            }
        }
    }
}
