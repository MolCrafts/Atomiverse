/// @file regressions/scf/uhf/minao.cpp
/// @brief Standalone CPU and optional CUDA replay of the PySCF 2.15.1 MINAO pins in this directory.
#include "atomiverse/cpu/scf/methods.h"
#include "cuda-uhf.h"
#ifdef __CUDACC__
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/scf/uhf.cuh"
#include <string_view>
#endif

#include <vector>

int main() {
    using namespace ATV;
    using namespace cpu::scf;
    struct Atom {
        int atomic_number;
        double x, y, z;
    };
    struct Case {
        const char* name;
        int na, nb, charge;
        InitGuess guess;
        std::vector<Atom> atoms;
        double energy;
        std::vector<double> gradient;
    };
    const Case cases[] = {
        {"He",
         1,
         1,
         0,
         InitGuess::MINAO,
         {{2, 0, 0, 0}},
         -2.8077839575399741,
         {0, 0, 0}},
        {"Li",
         2,
         1,
         0,
         InitGuess::MINAO,
         {{3, 0, 0, 0}},
         -7.3155259812810876,
         {-5.3863873273557e-32, 0, 0}},
        {"Be",
         2,
         2,
         0,
         InitGuess::MINAO,
         {{4, 0, 0, 0}},
         -14.351880476202021,
         {0, 0, 0}},
        {"B",
         3,
         2,
         0,
         InitGuess::MINAO,
         {{5, 0, 0, 0}},
         -24.148988598853649,
         {6.0941155230519e-31, 0, 0}},
        {"HeH+",
         1,
         1,
         1,
         InitGuess::MINAO,
         {{2, 0, 0, 0}, {1, 0, 0, 0.77}},
         -2.8409774566177464,
         {0, 0, 0.1082725467429, 0, 0, -0.1082725467429}},
        {"LiH",
         2,
         2,
         0,
         InitGuess::MINAO,
         {{3, 0, 0, 0}, {1, 0, 0, 1.6}},
         -7.8618647698086503,
         {-6.5655416521721e-17, -7.5706334741179e-17, -0.017263498365081,
          6.5655416521721e-17, 7.5706334741179e-17, 0.017263498365081}},
        {"BeH",
         3,
         2,
         0,
         InitGuess::MINAO,
         {{4, 0, 0, 0}, {1, 0, 0, 1.34}},
         -14.934755416975991,
         {-8.7007728860767e-17, 9.6734395220183e-17, -0.015232610925813,
          8.7007728860767e-17, -9.6734395220183e-17, 0.015232610925812}},
        {"BH",
         3,
         3,
         0,
         InitGuess::MINAO,
         {{5, 0, 0, 0}, {1, 0, 0, 1.23}},
         -24.752826554334753,
         {7.5424220167029e-17, -5.4587476917265e-17, -0.0095734570852132,
          -7.5424220167031e-17, 5.4587476917266e-17, 0.0095734570852121}},
        {"water",
         5,
         5,
         0,
         InitGuess::MINAO,
         {{8, 0, 0, 0.117}, {1, 0, 0.757, -0.468}, {1, 0, -0.757, -0.468}},
         -74.962827816531387,
         {1.3517993008669e-16, -1.8041124150159e-16, -0.063513809315166,
          3.1049043689496e-17, -0.024631071777731, 0.031756904657579,
          -1.6622897377618e-16, 0.024631071777732, 0.031756904657577}},
        {"methane",
         5,
         5,
         0,
         InitGuess::MINAO,
         {{6, 0, 0, 0},
          {1, 0.629, 0.629, 0.629},
          {1, -0.629, -0.629, 0.629},
          {1, -0.629, 0.629, -0.629},
          {1, 0.629, -0.629, -0.629}},
         -39.726724240940513,
         {2.6020852139652e-16, 2.7408630920434e-16, 1.7347234759768e-16,
          0.0032857807078095, 0.0032857807078109, 0.0032857807078097,
          -0.0032857807078098, -0.003285780707809, 0.0032857807078098,
          -0.0032857807078106, 0.0032857807078108, -0.0032857807078104,
          0.00328578070781, -0.0032857807078105, -0.0032857807078099}},
        {"OH",
         5,
         4,
         0,
         InitGuess::MINAO,
         {{8, 0, 0, 0}, {1, 0, 0, 0.96966}},
         -74.362633276842104,
         {7.6587314121294e-17, 2.0381714295378e-16, 0.056145481913301,
          -7.6587314121294e-17, -2.0381714295378e-16, -0.0561454819133}},
        {"O2",
         9,
         7,
         0,
         InitGuess::MINAO,
         {{8, 0, 0, 0}, {8, 0, 0, 1.2075}},
         -147.63394678545021,
         {1.8978022869704e-16, 1.2204107475615e-16, 0.02481404602209,
          -1.8978022869704e-16, -1.2204107475615e-16, -0.024814046022094}},
        {"O2-Hcore",
         9,
         7,
         0,
         InitGuess::Hcore,
         {{8, 0, 0, 0}, {8, 0, 0, 1.2075}},
         -147.37855914166414,
         {-1.8333542928054e-13, -2.4151214176109e-13, 0.36275321869654,
          1.8333542928054e-13, 2.4151214176109e-13, -0.36275321869654}},
    };
    int failures = 0;
#ifdef __CUDACC__
    // F has occupied auxiliary columns but no target STO-3G shells.
    cpu::Frame fluorine(1);
    fluorine.span(kAtom_atomic_number)[0] = 9;
    fluorine.box = cpu::Box::cubic(20);
    try {
        ATV::cuda::scf::UHF device{BasisSet::STO3G, 5, 4};
        device.run(fluorine);
        ++failures;
    } catch (const std::invalid_argument& error) {
        std::printf("F rejection: %s\n", error.what());
        failures += std::string_view(error.what()).find("STO-3G target for Z=9")
                    == std::string_view::npos;
    }
#endif
    for (const auto& test : cases) {
        for (bool forces : {false, true}) {
            cpu::Frame frame(test.atoms.size());
            frame.box = cpu::Box::cubic(20);
            for (std::size_t i = 0; i < test.atoms.size(); ++i) {
                auto [atomic_number, x, y, z] = test.atoms[i];
#ifdef __CUDACC__
                // Match upload_position before either solver sees the Frame.
                if (test.guess == InitGuess::MINAO) {
                    x = static_cast<ATV::cuda::mixed_t>(x);
                    y = static_cast<ATV::cuda::mixed_t>(y);
                    z = static_cast<ATV::cuda::mixed_t>(z);
                }
#endif
                frame.span(kAtom_atomic_number)[i] = atomic_number;
                frame.span(kAtom_x)[i] = x;
                frame.span(kAtom_y)[i] = y;
                frame.span(kAtom_z)[i] = z;
            }
            UHF method{BasisSet::STO3G, test.na, test.nb,
                       test.charge,     1e-12,   200};
            method.init_guess = test.guess;
            method.lindep_threshold = 1e-6;
            method.conv_tol_grad = 1e-8;
            method.damping_factor = 0;
            method.diis_start_iter = 1;
            method.diis_max_vectors = 8;
#ifdef __CUDACC__
            if (test.guess == InitGuess::MINAO)
                method.conv_tol_grad = 1e-13;
#endif
            GradientResult result;
            if (forces) {
                result = method.forces(frame);
                for (double force : result.forces)
                    if (!std::isfinite(force))
                        ++failures;
                failures += cuda_uhf_case::check_grad(
                    test.name,
                    {method.energy(), method.converged(), result.forces},
                    test.energy, test.gradient.data(), test.atoms.size());
            } else {
                method.run(frame);
                std::printf("%s run %.15f\n", test.name, method.energy());
                if (!method.converged()
                    || !(std::abs(method.energy() - test.energy) < 1e-8))
                    ++failures;
            }
#ifdef __CUDACC__
            if (test.guess != InitGuess::MINAO)
                continue;
            ATV::cuda::scf::UHF device{BasisSet::STO3G, test.na, test.nb,
                                       test.charge,     1e-13,   200};
            if (forces) {
                const auto gpu = device.forces(frame);
                failures += !device.last_force_on_device();
                failures += cuda_uhf_case::check_grad(
                    test.name,
                    {device.energy(), device.converged(), gpu.forces},
                    test.energy, test.gradient.data(), test.atoms.size());
                for (int a = 0; a < static_cast<int>(test.atoms.size()); ++a)
                    for (int d = 0; d < 3; ++d) {
                        const double host =
                            cuda_uhf_case::grad_ha_bohr(result.forces, a, d);
                        const double actual =
                            cuda_uhf_case::grad_ha_bohr(gpu.forces, a, d);
                        const double scale =
                            std::abs(test.gradient[3 * a + d]) < 1e-12
                                ? 1
                                : std::abs(host);
                        if (!(std::abs(actual - host) < 1e-9 * scale)) {
                            std::printf("FAIL %s gradient[%d,%d] CPU %.17g "
                                        "CUDA %.17g\n",
                                        test.name, a, d, host, actual);
                            ++failures;
                        }
                    }
            } else {
                device.run(frame);
            }
            std::printf("%s CUDA %.15f\n", test.name, device.energy());
            if (!device.last_scf_on_device() || !device.converged()
                || !(std::abs(device.energy() - test.energy) < 1e-8)
                || !(std::abs(device.energy() - method.energy())
                     < 1e-9 * std::abs(method.energy())))
                ++failures;
#endif
        }
    }
    return failures != 0;
}
