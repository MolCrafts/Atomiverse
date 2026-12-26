// Pipe closed_form_check.py into this public Evaluate client (REFERENCE.md).
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/potentials/pim_induced_dipole.h"

using namespace ATV;
#ifdef PIM_CUDA
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pim_induced_dipole.cuh"
namespace backend = ATV::cuda;
#else
namespace backend = ATV::cpu;
#endif

// Print all components in tag order for direct FP64 backend comparison.
void snapshot(const std::string& name, cpu::Frame& f,
              const backend::PimInducedDipole& pim) {
    std::cout << "{\"case\":\"" << name
              << "\",\"iterations\":" << pim.last_pol_iters() << ",\"values\":["
              << f.meta.get(kEnergy) << "," << pim.last_pol_energy();
    for (int c = 0; c < 6; ++c)
        std::cout << "," << f.meta.get(kStress)[c];
    for (int tag = 1; tag <= f.nlocal(); ++tag) {
        int i = 0;
        while (i < f.nlocal() && f.span(kAtom_tag)[i] != tag)
            ++i;
        if (i == f.nlocal())
            throw std::runtime_error("missing tag");
        int j = i;
#ifdef PIM_CUDA
        auto tags = pim.dipole_tags();
        j = std::find(tags.begin(), tags.end(), tag) - tags.begin();
#endif
        for (int c = 0; c < 3; ++c)
            std::cout << "," << pim.last_mu().at(3 * j + c);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            std::cout << "," << f.span(key)[i];
    }
    std::cout << "]}\n";
}

void dynamics() {
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(24);
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_tag)[i] = 3 - i;
        f.span(kAtom_type)[i] = 1 + i % 2;
        f.span(kAtom_mass)[i] = 12;
        f.span(kAtom_charge)[i] = i ? 0.25 : -0.5;
        f.span(kAtom_x)[i] = 5 + 2 * i;
        f.span(kAtom_y)[i] = 6 + i * i;
        f.span(kAtom_z)[i] = 8 - 0.75 * i;
        f.span(kAtom_vx)[i] = i;
        f.span(kAtom_vy)[i] = f.span(kAtom_vz)[i] = 0;
    }
    backend::PimInducedDipole pim(8, {0, 1, 1.5}, 0.39, 1e-12);
    pim.tt_b = 1.5;
    backend::md::MD sim;
    sim.set_units("metal");
#ifdef PIM_CUDA
    sim.set_neighbor(backend::NeighborList{8, 0.5});
#endif
    sim.set_integrator(backend::md::VelocityVerlet{1e-5});
    sim.set_evaluator_ref(pim);
    sim.set_thermo(1, {"pe", "press"});
    sim.build();
    for (int run = 0; run < 2; ++run) {
        sim.run(f, 4);
        snapshot("md" + std::to_string(run), f, pim);
    }
}

void bulk(double moment, double energy) {
    cpu::Frame f(50000);
    f.box = cpu::Box::orthorhombic(160, 100, 100);
    for (int i = 0; i < f.nlocal(); ++i) {
        const int cell = i / 2, ion = i % 2;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = ion + 1;
        f.span(kAtom_mass)[i] = 12;
        f.span(kAtom_charge)[i] = ion ? -1 : 1;
        f.span(kAtom_x)[i] = 4 * (cell % 40) + 1.5 * ion;
        f.span(kAtom_y)[i] = 4 * (cell / 40 % 25) + 2 * ion;
        f.span(kAtom_z)[i] = 4 * (cell / 1000) + 2 * ion;
    }
    backend::PimInducedDipole pim(10, {0, 0, 1.5}, 0.39, 1e-12);
    pim.tt_b = 1.5;
    backend::Evaluate eval;
    eval.set_units("metal");
#ifdef PIM_CUDA
    eval.set_neighbor(backend::NeighborList{10, 0.5});
#endif
    eval.set_evaluator_ref(pim);
    eval.build();
    using Clock = std::chrono::steady_clock;
    for (int run = 0; run < 2; ++run) {
        const auto start = Clock::now();
        eval.run(f);
        const double seconds =
            std::chrono::duration<double>(Clock::now() - start).count();
        double error = 0;
        for (int i = 0; i < f.nlocal(); ++i) {
            const double expected = f.span(kAtom_type)[i] == 2 ? moment : 0;
            const double mx = pim.last_mu().at(3 * i);
            if (!std::isfinite(mx))
                throw std::runtime_error("nonfinite moment");
            error = std::max(error, std::abs(mx - expected));
        }
        std::cout << "{\"bulk\":" << run << ",\"seconds\":" << seconds
                  << ",\"iterations\":" << pim.last_pol_iters()
                  << ",\"energy\":" << f.meta.get(kEnergy)
                  << ",\"max_mx_error\":" << error << "}" << std::endl;
        if (!(std::abs(f.meta.get(kEnergy) - energy) < 1e-9 * std::abs(energy))
            || error >= 1e-9 * std::abs(moment))
            throw std::runtime_error("bulk mismatch");
    }
}

int main() {
    std::cout << std::setprecision(17);
    bool pinned = false;
    int cases = 0;
    for (std::string line; std::getline(std::cin, line);) {
        constexpr std::string_view prefix = "# bulk N=50000 neighbors mx U ";
        if (line.starts_with(prefix)) {
            std::istringstream pin(line.substr(prefix.size()));
            int neighbors;
            double moment, energy;
            if (!(pin >> neighbors >> moment >> energy) || neighbors != 140)
                throw std::runtime_error("invalid bulk pin");
            dynamics();
            bulk(moment, energy);
            pinned = true;
            continue;
        }
        if (line.starts_with('#'))
            continue;
        std::istringstream row(line);
        row.exceptions(std::ios::failbit);
        std::string name;
        double a0, a1, a, b, d[3], m[2], energy, force[3], virial[6];
        row >> name >> a0 >> a1 >> a >> b >> d[0] >> d[1] >> d[2] >> m[0]
            >> m[1] >> energy;
        for (double& x : force)
            row >> x;
        for (double& x : virial)
            row >> x;
        double field, coupling;
        row >> field >> coupling;
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(50);
        for (int i = 0; i < 2; ++i) {
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_type)[i] = i + 1;
            f.span(kAtom_mass)[i] = 1;
            f.span(kAtom_charge)[i] = i ? -1 : 1;
            f.span(kAtom_x)[i] = 10 + i * d[0];
            f.span(kAtom_y)[i] = 10 + i * d[1];
            f.span(kAtom_z)[i] = 10 + i * d[2];
        }
        backend::PimInducedDipole pim(20, {0, a0, a1}, a,
                                      name == "bare" ? 1e-14 : 1e-12, 500);
        pim.tt_b = b;
        backend::Evaluate eval;
        eval.set_units("metal");
#ifdef PIM_CUDA
        eval.set_neighbor(backend::NeighborList{20, 0.5});
#endif
        eval.set_evaluator_ref(pim);
        eval.build();
        eval.run(f);
        const bool inactive = a0 == 0 && a1 == 0;
        if (!pim.last_pol_converged()
            || (pim.last_pol_iters() == 0) != inactive)
            throw std::runtime_error(name + " SCC status");
        auto check = [&](const char* key, double value, double ref,
                         double tol = 0.) {
            if (tol == 0)
                tol = ref == 0 ? 1e-12 : 1e-9 * std::abs(ref);
            if (!(std::abs(value - ref) < tol) || (inactive && value != 0)) {
                std::cerr << name << ' ' << key << " got " << value
                          << " expected " << ref << '\n';
                throw std::runtime_error("dimer mismatch");
            }
        };
        check("energy", f.meta.get(kEnergy), energy);
        check("pair", f.meta.get(kEnergyPair), energy);
        check("polarization", pim.last_pol_energy(), energy);
        for (int c = 0; c < 6; ++c)
            check("virial", f.meta.get(kStress)[c], virial[c]);
        double residual = 0;
        for (int i = 0; i < 2; ++i) {
            const int site = f.span(kAtom_tag)[i] - 1;
            if (site < 0 || site > 1 || f.span(kAtom_tag)[1 - i] == site + 1)
                throw std::runtime_error("invalid dimer tags");
            const double forces[] = {f.span(kAtom_fx)[i], f.span(kAtom_fy)[i],
                                     f.span(kAtom_fz)[i]};
            for (int c = 0; c < 3; ++c) {
                const double expected =
                    (site ? a1 : a0)
                    * (field * d[c] / 3
                       + coupling * pim.last_mu().at(3 * (1 - i) + c));
                residual = std::max(
                    residual, std::abs(pim.last_mu().at(3 * i + c) - expected));
                check("dipole", pim.last_mu().at(3 * i + c),
                      m[site] * d[c] / 3);
                check("force", forces[c], site ? -force[c] : force[c]);
            }
            if (name == "bare") {
                constexpr double bohr = 0.529177210903, ha = 27.211386245988;
                const double mu = site ? 0.34109164490134 : 0.23523561717334;
                const double fx = 0.0067922032485569;
                const double u = -0.0089660039191731;
                check("MW mu", pim.last_mu()[3 * i] / bohr, mu);
                check("MW force", forces[0] * bohr / ha, site ? -fx : fx,
                      1e-7 * fx);
                check("MW energy", f.meta.get(kEnergy) / ha, u, -1e-7 * u);
            }
            if (name == "thole") {
                constexpr double scale = 14.399645 / units::coulomb;
                check("archived U", f.meta.get(kEnergy) * scale,
                      -0.12040946414707571, 1e-9);
                check("archived Fx", forces[0] * scale,
                      (site ? -1 : 1) * 0.040341072868572643, 1e-8);
            }
        }
        check("axial SCC residual", residual, 0, pim.pol_tol);
        std::cout << name << " passed in " << pim.last_pol_iters()
                  << " iterations, max residual " << residual << "\n";
        snapshot(name, f, pim);
        ++cases;
    }
    return pinned && cases == 7 ? 0 : 1;
}
