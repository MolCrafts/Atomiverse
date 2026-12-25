/// @brief Public KUHF comparison with the PySCF pins in REFERENCE.md.
#include <array>
#include <chrono>
#include <cmath>
#ifdef __CUDACC__
#include "atomiverse/cuda/scf/kuhf.cuh"
#endif
#include <cstdio>
#include <utility>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/kuhf.h"

int main() {
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(4 * units::kBohrInAngstrom);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = frame.span(kAtom_y)[i] = 0;
        frame.span(kAtom_z)[i] = i * 1.4 * units::kBohrInAngstrom;
    }
    struct Pin {
        std::array<int, 3> mesh;
        int alpha, beta;
        double total;
        std::vector<int> masks;
    };
    const Pin cases[] = {
        {{2, 1, 1}, 3, 1, -0.7658470471886611, {1, 1, 1, 0, 1, 0, 0, 0}},
        {{1, 1, 2}, 3, 1, -1.1939239018247187, {1, 0, 1, 1, 1, 0, 0, 0}},
        {{2, 1, 1}, 2, 2, -1.4471748215213553, {1, 0, 1, 0, 1, 0, 1, 0}},
    };
    bool pass = true;
    for (const auto& pin : cases) {
        cpu::scf::KUHF method{
            cpu::scf::BasisSet::STO3G, pin.mesh, pin.alpha, pin.beta, 0, 1e-12};
        for (bool write : {false, true}) {
            frame.meta.get(kEnergy) = 11;
            frame.meta.get(kEnergyElectronic) = 12;
            const auto start = std::chrono::steady_clock::now();
            if (write)
                method.run(frame);
            else
                method.run(std::as_const(frame));
            const auto mid = std::chrono::steady_clock::now();
            const double ev = method.energy() * units::kHartreeInEv;
            std::printf(
                "mesh=%dx%dx%d alpha=%d write=%d converged=%d iterations=%d "
                "total=%.16f frame=%.16f electronic_frame=%.16f\n",
                pin.mesh[0], pin.mesh[1], pin.mesh[2], pin.alpha, write,
                method.converged(), method.iterations(), method.energy(),
                frame.meta.get(kEnergy), frame.meta.get(kEnergyElectronic));
            pass &=
                method.converged()
                && std::abs(method.energy() - pin.total) <= 1e-6
                && std::abs(frame.meta.get(kEnergy) - (write ? ev : 11)) <= 1e-8
                && std::abs(frame.meta.get(kEnergyElectronic)
                            - (write ? ev : 12))
                       <= 1e-8;
#ifdef __CUDACC__
            cuda::scf::KUHF gpu{method.basis, pin.mesh, pin.alpha,
                                pin.beta,     0,        1e-12};
            frame.meta.get(kEnergy) = 11;
            frame.meta.get(kEnergyElectronic) = 12;
            const auto before = std::chrono::steady_clock::now();
            if (write)
                gpu.run(frame);
            else
                gpu.run(std::as_const(frame));
            const auto end = std::chrono::steady_clock::now();
            pass &=
                gpu.converged() && gpu.iterations() == method.iterations()
                && gpu.occupations() == pin.masks
                && std::abs(gpu.energy() - method.energy())
                       <= 1e-9 * std::abs(method.energy())
                && std::abs(gpu.energy() - pin.total) <= 1e-6
                && std::abs(gpu.electronic_energy()
                            - (pin.total + 0.6281049380287604))
                       <= 1e-6
                && std::abs(frame.meta.get(kEnergy) - (write ? ev : 11)) <= 1e-8
                && std::abs(frame.meta.get(kEnergyElectronic)
                            - (write ? ev : 12))
                       <= 1e-8;
            std::printf(
                R"({"alpha":%d,"ka":%d,"write":%d,"cpu":%.16f,"gpu":%.16f,"electronic":%.16f,"iterations":%d,"masks_match":%d,"cpu_s":%.8f,"gpu_s":%.8f,"pass":%d})"
                "\n",
                pin.alpha, pin.mesh[0], write, method.energy(), gpu.energy(),
                gpu.electronic_energy(), gpu.iterations(),
                gpu.occupations() == pin.masks,
                std::chrono::duration<double>(mid - start).count(),
                std::chrono::duration<double>(end - before).count(), pass);
#endif
        }
    }
#ifdef __CUDACC__
    cuda::scf::KUHF limited{
        cpu::scf::BasisSet::STO3G, {2, 1, 1}, 3, 1, 0, 1e-12, 1};
    try {
        limited.run(frame);
        return 2;
    } catch (const std::runtime_error& e) {
        pass &= !limited.converged()
                && std::string(e.what()).find("did not converge")
                       != std::string::npos;
    }
#endif
    return pass ? 0 : 1;
}
