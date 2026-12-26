/// Public KRHF check against PySCF 2.15.1 (krhf-fermi.jsonl).
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/krhf.h"

#ifdef __CUDACC__
#include "atomiverse/cuda/scf/krhf.cuh"
#endif

int main() {
    using namespace ATV;
    struct Pin {
        std::array<int, 3> mesh;
        double sigma, energy, free_energy, entropy, mu;
        std::vector<double> weighted;
        int atoms = 2;
    };
    const Pin pins[] = {
        {{1, 1, 2},
         0.1,
         -1.3376977868203779,
         -1.3580669583242102,
         0.20369171503832278,
         -0.11611073261586645,
         {0.9981760780641414, 1.581077368832063e-06, 0.9816387530077975,
          0.020183587850692394}},
        {{1, 1, 2},
         0.05,
         -1.3538768027766914,
         -1.3541770581153039,
         0.006005106772247743,
         -0.12039180789493047,
         {0.9999964537083582, 2.2366432727018555e-12, 0.9996713777558924,
          0.0003321685335128422}},
        {{1, 1, 2},
         0.01,
         -1.3541438798330376,
         -1.3541438798330376,
         6.055981695469944e-16,
         -0.10673965242137784,
         {1.0, 0.0, 1.0, 1.5650127830384143e-17}},
        {{1, 1, 2},
         0.001,
         -1.3541438798330376,
         -1.3541438798330376,
         -0.0,
         0.23652311189647435,
         {1.0, 0.0, 1.0, 0.0}},
        {{1, 1, 2},
         0.0,
         -1.354143879833038,
         -1.354143879833038,
         0,
         0,
         {1.0, 0.0, 1.0, 0.0}},
        {{2, 1, 1},
         0.1,
         -1.4469735151903738,
         -1.447195521377474,
         0.0022200618710033447,
         0.31880451837043483,
         {0.9999814023823306, 7.07137332753401e-05, 0.9999150832879384,
          3.2800596455694654e-05}},
        {{2, 1, 1},
         0.05,
         -1.4471748085616611,
         -1.4471748221985654,
         2.7273808604780467e-07,
         0.3242502634263394,
         {0.9999999996899656, 5.572935602533246e-09, 0.9999999935379267,
          1.1991722589156868e-09}},
        {{2, 1, 1},
         0.01,
         -1.447174821521355,
         -1.447174821521355,
         -0.0,
         0.2904326750859241,
         {1.0, 0.0, 1.0, 0.0}},
        {{2, 1, 1},
         0.001,
         -1.4471748215213553,
         -1.4471748215213553,
         -0.0,
         0.2904326750859241,
         {1.0, 0.0, 1.0, 0.0}},
        {{2, 1, 1},
         0.0,
         -1.447174821521355,
         -1.447174821521355,
         0,
         0,
         {1.0, 0.0, 1.0, 0.0}},
        {{2, 1, 2},
         0.1,
         -1.1742701098432207,
         -1.195513167625534,
         0.2124305778231338,
         -0.0009502561329249191,
         {0.49958790857712226, 1.5510956667568062e-06, 0.49594856284604283,
          0.020947589530651414, 0.4980416953705273, 7.021054449430351e-07,
          0.48346036029303874, 0.002011630181505507}},
        {{2, 1, 2},
         0.05,
         -1.1907044016520312,
         -1.1911796659507012,
         0.009505285973402933,
         -0.009975906881229919,
         {0.4999995915101757, 3.837511155204754e-12, 0.49996388728405494,
          0.0005950404212941, 0.4999911989002788, 8.023294584192441e-13,
          0.49944414093508493, 6.1409444718833825e-06}},
        {{2, 1, 2},
         0.01,
         -1.1911197473551587,
         -1.1911197473551594,
         6.618321198510732e-14,
         -0.01129459383709149,
         {0.5, 0.0, 0.5, 1.0086453173281748e-15, 0.5, 0.0, 0.4999999999999991,
          0.0}},
        {{2, 1, 2},
         0.001,
         -1.1911197473551587,
         -1.1911197473551587,
         -0.0,
         -0.026104576722038253,
         {0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0}},
        {{2, 1, 2},
         0.0,
         -1.1911197473551596,
         -1.1911197473551596,
         0,
         0,
         {0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0}},
        {{1, 1, 2},
         0.1,
         -2.4711177171512997,
         -2.6326988284115425,
         1.6158111126024286,
         -0.1307083705559188,
         {0.9976042980765191, 0.5186063188706518, 0.518606318860355,
          4.704970248708991e-06, 0.9808991064919345, 0.9808991064916781,
          0.001690073119359575, 0.0016900731192533982},
         4},
    };
    bool ok = true;
    for (const auto& pin : pins) {
        const int atoms = pin.atoms;
        const int cycles = atoms == 4 ? 120 : 40;
        cpu::Frame frame(atoms);
        const double edge = 4 * units::kBohrInAngstrom;
        frame.box =
            cpu::Box::orthorhombic(edge, edge, atoms == 4 ? 2 * edge : edge);
        for (int i = 0; i < atoms; ++i) {
            frame.span(kAtom_atomic_number)[i] = 1;
            frame.span(kAtom_x)[i] = frame.span(kAtom_y)[i] = 0;
            frame.span(kAtom_z)[i] =
                i * (atoms == 4 ? 2 : 1.4) * units::kBohrInAngstrom;
        }
        const auto [nx, ny, nz] = pin.mesh;
        const int nk = nx * ny * nz;
        cpu::scf::KRHF reference{
            cpu::scf::BasisSet::STO3G, pin.mesh, 0, 1e-12, cycles, pin.sigma};
#ifdef __CUDACC__
        cuda::scf::KRHF gpu{reference.basis, pin.mesh, 0,
                            1e-12,           cycles,   pin.sigma};
#endif
        for (bool write : {false, true}) {
            auto verify = [&](auto& method) -> int {
                frame.meta.get(kEnergy) = 11;
                frame.meta.get(kEnergyElectronic) = 12;
                const auto start = std::chrono::steady_clock::now();
                if (write)
                    method.run(frame);
                else
                    method.run(std::as_const(frame));
                const std::chrono::duration<double> elapsed =
                    std::chrono::steady_clock::now() - start;
                std::printf(
                    "H%d %dx%dx%d width=%.4g write=%d iterations=%d E=%.16g "
                    "A=%.16g S=%.16g mu=%.16g N=%.16g seconds=%.6g\n",
                    atoms, nx, ny, nz, pin.sigma, write, method.iterations(),
                    method.energy(), method.free_energy(), method.entropy(),
                    method.chemical_potential().value_or(0),
                    method.electron_count(), elapsed.count());
                auto check = [&](const char* name, double got, double want,
                                 double tol) {
                    if (!(std::abs(got - want) <= tol)) {
                        std::fprintf(
                            stderr,
                            "%dx%dx%d width=%g %s got %.16g expected %.16g\n",
                            nx, ny, nz, pin.sigma, name, got, want);
                        ok = false;
                    }
                };
                check("E", method.energy(), pin.energy, 1e-6);
                check("A", method.free_energy(), pin.free_energy, 1e-6);
                check("A identity", method.free_energy(),
                      method.energy() - pin.sigma * method.entropy(), 1e-14);
                check("S", method.entropy(), pin.entropy, pin.sigma ? 1e-6 : 0);
                check("N", method.electron_count(), atoms, 1e-12);
                if (!method.converged()
                    || method.chemical_potential().has_value()
                           != (pin.sigma > 0))
                    return 1;
                if (pin.sigma > 0)
                    check("mu", method.chemical_potential().value(), pin.mu,
                          1e-6);
                const double ev = method.energy() * units::kHartreeInEv;
                check("Frame", frame.meta.get(kEnergy), write ? ev : 11, 1e-8);
                check("electronic", frame.meta.get(kEnergyElectronic),
                      write ? ev : 12, 1e-8);
                if (method.occupations().size() != static_cast<std::size_t>(nk))
                    return 1;
                std::size_t i = 0;
                for (const auto& block : method.occupations()) {
                    if (block.size() != static_cast<std::size_t>(atoms))
                        return 1;
                    for (double occ : block)
                        check("weighted", occ / nk, pin.weighted.at(i++),
                              pin.sigma ? 1e-6 : 0);
                }
#ifdef __CUDACC__
                auto parity = [&](const char* name, double got, double cpu) {
                    check(name, got, cpu, 1e-9 * std::abs(cpu));
                };
                parity("CPU E", method.energy(), reference.energy());
                parity("CPU A", method.free_energy(), reference.free_energy());
                parity("CPU N", method.electron_count(),
                       reference.electron_count());
                parity("CPU S", method.entropy(), reference.entropy());
                parity("CPU mu", method.chemical_potential().value_or(0),
                       reference.chemical_potential().value_or(0));
                for (int k = 0; k < nk; k++)
                    for (int b = 0; b < atoms; b++)
                        parity("CPU occupation", method.occupations()[k][b],
                               reference.occupations()[k][b]);
#endif
                return 0;
            };
            if (verify(reference))
                return 1;
#ifdef __CUDACC__
            if (verify(gpu))
                return 1;
#endif
        }
    }
    return ok ? 0 : 1;
}
