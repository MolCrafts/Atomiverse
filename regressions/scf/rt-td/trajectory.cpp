/// Public trajectory client. Arguments: molecule, dt, steps, z kick, frozen (0/1), stride.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/rt_td.h"
#ifdef __CUDACC__
#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/rt_td.cuh"
#endif
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    using namespace ATV;
    if (argc != 7)
        return 2;
    const std::string molecule = argv[1];
    const bool spherical = molecule == "water-def2svp";
    const bool water = molecule == "water-sto3g" || spherical;
    const auto basis =
        spherical ? cpu::scf::BasisSet::Def2SVP : cpu::scf::BasisSet::STO3G;
    if (!water && molecule != "h2-1.4-bohr" && molecule != "h2-1.8-bohr")
        return 2;
    const double half = molecule == "h2-1.4-bohr" ? .7 : .9;
    cpu::Frame frame(water ? 3 : 2);
    for (int i = 0; i < (water ? 3 : 2); ++i) {
        frame.span(kAtom_atomic_number)[i] = water && i == 0 ? 8 : 1;
        frame.span(kAtom_x)[i] = 0;
        frame.span(kAtom_y)[i] =
            (water && i ? (i == 1 ? 1.43 : -1.43) : 0) * units::kBohrInAngstrom;
        frame.span(kAtom_z)[i] = (water ? (i ? -1.1 : 0) : (i ? half : -half))
                                 * units::kBohrInAngstrom;
    }
    frame.box = cpu::Box::cubic(40.);
    cpu::scf::RHF hf(basis, 0, 1e-12, 200);
    // The energy tolerance alone permits a sqrt(tol) orbital residual.
    hf.conv_tol_grad = 1e-12;
    cpu::scf::RTTDHF rt(hf, std::stod(argv[2]), std::stoll(argv[3]),
                        {0, 0, std::stod(argv[4])}, std::stoi(argv[5]),
                        std::stoll(argv[6]));
    auto trace = rt.run(frame);
#ifdef __CUDACC__
    cuda::scf::RHF gpu(basis, 0, 1e-12, 200, 0., false);
    cuda::scf::RTTDHF device(gpu, std::stod(argv[2]), std::stoll(argv[3]),
                             {0, 0, std::stod(argv[4])}, std::stoi(argv[5]),
                             std::stoll(argv[6]));
    auto result = device.run(frame);
    if (trace.nao != result.nao
        || trace.samples.size() != result.samples.size())
        return 3;
    for (size_t i = 0; i < trace.samples.size(); ++i) {
        const auto& cpu_sample = trace.samples[i];
        const auto& gpu_sample = result.samples[i];
        auto compare = [i](auto expected, auto actual) {
            if (!(std::abs(expected - actual)
                  <= std::max(1e-10, 1e-9 * std::abs(expected)))) {
                std::cerr << "Sample " << i << " expected "
                          << std::setprecision(17) << expected << " got "
                          << actual << "\n";
                throw std::runtime_error("CUDA trajectory mismatch");
            }
        };
        if (cpu_sample.time != gpu_sample.time
            || cpu_sample.density.size() != gpu_sample.density.size())
            return 4;
        for (int a = 0; a < 3; ++a)
            compare(cpu_sample.dipole[a], gpu_sample.dipole[a]);
        compare(cpu_sample.electrons, gpu_sample.electrons);
        if (!(gpu_sample.hermiticity <= 1e-11
              && gpu_sample.idempotency <= 1e-9))
            return 5;
        for (size_t j = 0; j < cpu_sample.density.size(); ++j)
            compare(cpu_sample.density[j], gpu_sample.density[j]);
    }
    trace = std::move(result);
#endif
    std::cout << std::setprecision(17);
    for (const auto& s : trace.samples) {
        std::cout << "RT " << s.time;
        for (double d : s.dipole)
            std::cout << " " << d;
        std::cout << " " << s.electrons << " " << s.hermiticity << " "
                  << s.idempotency;
        for (auto z : s.density)
            std::cout << " " << z.real() << " " << z.imag();
        std::cout << "\n";
    }
}
