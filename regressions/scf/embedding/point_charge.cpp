/// Standalone public RHF comparison. See REFERENCE.md for units and provenance.
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/units/frame.h"
#ifdef __CUDACC__
#include "atomiverse/cuda/scf/rhf.cuh"
#endif

namespace {
using namespace ATV;
using Vector = std::array<double, 3>;

struct Case {
    const char* name;
    std::vector<cpu::EmbeddingSite> sites;
    double energy;
    std::vector<Vector> forces; // Ha/Bohr, nuclei then sites
};

// pyscf_point_charge.jsonl, in file order.
const Case cases[] = {
    {"axial",
     {{0, 0, 3, 0.5}, {0, 0, -3, -0.5}},
     -74.9841893192054,
     {{-5.081539323396328e-17, 2.42861286636753e-17, 0.06305344138352353},
      {1.9713738773977187e-16, 0.017882928800846187, -0.03119548802615557},
      {-1.4600848458151701e-16, -0.017882928800846187, -0.03119548802615446},
      {8.493574494722775e-20, -1.3010426069826053e-18, -0.004053776960403238},
      {-3.9844566923884637e-19, -3.0357660829594124e-18,
       0.0033913116291847123}}},
    {"displaced",
     {{0.37, -0.21, 3.13, 0.5}, {0, 0, -3, -0.5}},
     -74.98298951849877,
     {{0.0011422765942853685, -0.0003520900820333465, 0.06281986600215062},
      {-0.00028720655555917335, 0.0180141108552343, -0.031149005214907488},
      {-0.00032090808273636297, -0.018046452493061693, -0.03166526077560894},
      {-0.0005340201735720869, 0.000372068534176765, -0.0033830946093105774},
      {-1.4178241774220952e-07, 1.2363185683366947e-05,
       0.0033774945976763893}}},
    {"zero",
     {{0, 0, 3, 0}, {0, 0, -3, 0}},
     -74.96302313846292,
     {{-4.7133322484862925e-17, 1.3877787807814457e-17, 0.06142775911808762},
      {1.024816754235924e-16, 0.023641338734798012, -0.030713879559041812},
      {-5.534835293872894e-17, -0.023641338734798456, -0.030713879559043145},
      {-0.0, -0.0, -0.0},
      {-0.0, -0.0, -0.0}}},
    {"vacuum",
     {},
     -74.96302313846289,
     {{-3.2641263997911415e-17, -5.30825383648903e-16, 0.06142775911807741},
      {2.670687289161472e-16, 0.02364133873479979, -0.030713879559039592},
      {-2.34427464918237e-16, -0.0236413387347989, -0.030713879559042923}}},
};

void check(const char* observable, double got, double want, double tolerance) {
    if (!(std::abs(got - want) <= tolerance)) {
        std::fprintf(stderr, "%s: got %.17g expected %.17g\n", observable, got,
                     want);
        throw std::runtime_error("point-charge comparison failed");
    }
}

auto compare(auto& rhf, Case pin, bool self) {
    std::printf("%s self=%d\n", pin.name, self);
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(20);
    for (int i = 0; i < 3; ++i) {
        frame.span(kAtom_atomic_number)[i] = i == 0 ? 8 : 1;
        frame.span(kAtom_x)[i] = 0;
        frame.span(kAtom_y)[i] = std::array{0., 0.7572, -0.7572}[i];
        frame.span(kAtom_z)[i] = i == 0 ? 0.1173 : -0.4692;
    }
    rhf.point_charges = pin.sites;
    rhf.embed_self_energy = self;
    if (self) {
        // Axial pair only: q1*q2/r and equal, opposite z forces.
        const double r = 6 * units::kAngstromInBohr;
        pin.energy -= 0.25 / r;
        pin.forces[3][2] -= 0.25 / (r * r);
        pin.forces[4][2] += 0.25 / (r * r);
    }
    auto check_energy = [&] {
        if (!rhf.converged())
            throw std::runtime_error("RHF did not converge");
        check("energy()", rhf.energy(), pin.energy, 1e-8);
        check("Frame energy", frame.meta.get(kEnergy) * units::kEvInHartree,
              pin.energy, 1e-8);
    };
    rhf.run(frame);
    check_energy();
    const auto result = rhf.forces(frame);
    check_energy();
    check("gradient energy", result.energy * units::kEvInHartree, pin.energy,
          1e-8);
    const auto& reaction = rhf.embedding_site_forces();
    if (reaction.size() != pin.sites.size() || result.forces.shape(0) != 3
        || result.forces.shape(1) != 3
        || result.embedding_forces.size() != 3 * reaction.size()
        || (!reaction.empty() && result.embedding_forces.shape(1) != 3))
        throw std::runtime_error("unexpected force dimensions");

    Vector net{}, delta{};
    const auto columns = std::array{kAtom_fx, kAtom_fy, kAtom_fz};
    for (std::size_t i = 0; i < pin.forces.size(); ++i) {
        Vector published;
        if (i < 3) {
            for (int d = 0; d < 3; ++d)
                published[d] = frame.span(columns[d])[i];
        } else {
            const auto& f = reaction[i - 3];
            published = {f.fx, f.fy, f.fz};
        }
        for (int d = 0; d < 3; ++d) {
            const double f =
                i < 3 ? result.forces(i, d) : result.embedding_forces(i - 3, d);
            check("published force", published[d], f, 1e-12);
            check("force", f * units::kEvPerAngstromInHartreePerBohr,
                  pin.forces[i][d], 1e-5);
            net[d] += f;
            delta[d] +=
                f - pin.forces[i][d] * units::kHartreePerBohrInEvPerAngstrom;
        }
        std::printf("F[%zu] %.17g %.17g %.17g eV/A\n", i, published[0],
                    published[1], published[2]);
    }
    check("net force", std::hypot(net[0], net[1], net[2]), 0, 1e-9);
    check("net difference", std::hypot(delta[0], delta[1], delta[2]), 0, 1e-9);
    std::printf("E %.17g Ha\n", rhf.energy());
    if (self) {
        // The Frame follows the caller's units, while GradientResult stays in eV and Å.
        units::annotate(frame, "electronic");
        auto real = units::convert(frame, "real");
        const auto fixed = rhf.forces(real);
        units::require_frame_units(real, units::Style::real);
        const auto restored = units::convert(real, "electronic");
        check("real gradient energy", fixed.energy, result.energy, 1e-9);
        check("real Frame energy", restored.meta.get(kEnergy), result.energy,
              1e-9);
        for (int d = 0; d < 3; ++d) {
            for (int i = 0; i < 3; ++i) {
                check("real nuclear force", fixed.forces(i, d),
                      result.forces(i, d), 1e-9);
                check("real Frame force", restored.span(columns[d])[i],
                      result.forces(i, d), 1e-9);
            }
            for (std::size_t i = 0; i < pin.sites.size(); ++i)
                check("real site force", fixed.embedding_forces(i, d),
                      result.embedding_forces(i, d), 1e-9);
        }
    }
    return result;
}
} // namespace

int main() {
    using namespace ATV::cpu::scf;
    RHF rhf{BasisSet::STO3G, 0, 1e-12, 200};
    rhf.conv_tol_grad = 1e-13;
#ifdef __CUDACC__
    ATV::cuda::scf::RHF gpu{BasisSet::STO3G, 0, 1e-13, 200};
#endif
    auto replay = [&](const Case& pin, bool self) {
        const auto cpu = compare(rhf, pin, self);
#ifdef __CUDACC__
        const auto device = compare(gpu, pin, self);
        check("CUDA energy", device.energy, cpu.energy,
              1e-9 * std::abs(cpu.energy));
        for (std::size_t i = 0; i < pin.forces.size(); ++i) {
            for (int d = 0; d < 3; ++d) {
                const bool symmetry = pin.sites.empty() || pin.sites[0].x == 0;
                if (symmetry && (d == 0 || (d == 1 && (i == 0 || i >= 3))))
                    continue;
                const auto component = [&](const auto& result) {
                    return i < 3 ? result.forces(i, d)
                                 : result.embedding_forces(i - 3, d);
                };
                check("CUDA force", component(device), component(cpu),
                      1e-9 * std::abs(component(cpu)));
            }
        }
#endif
    };
    for (const auto& pin : cases)
        replay(pin, false);
    replay(cases[0], true);
}
