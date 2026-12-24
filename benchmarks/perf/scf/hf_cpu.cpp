/// @file benchmarks/perf/scf/hf_cpu.cpp
/// @brief scf.hf-cpu: complete CPU HF calls (RHF, UHF, ROHF, GHF); each
///        sample builds a fresh Frame and method and runs the SCF (or the
///        analytic forces with --param forces=1).
///
/// Variant METHOD-SYSTEM-BASIS. Systems: `water` (a chain of --size waters
/// 4 Å apart, default 4), `o2` (triplet, 1.207 Å), `h2` (0.74 Å), `h3` (unit
/// equilateral triangle; GHF from a non-collinear guess). Bases sto3g
/// (Cartesian) and def2svp. Options: --param cache_mb=MB (exact-J/K cache
/// budget, default 4000; 0 streams), --param forces=1, --param mpi=1
/// (collective J/K when atv_perf runs under mpiexec). SCF: Hcore guess,
/// energy 1e-10, gradient 1e-8, DIIS 8 from iteration 1 (GHF: damping
/// off, spin rotation 2π/3). With ATV_LOG_LEVEL=debug the engine logs its
/// exact-J/K build, J/K and SCF-loop phases (scf/profile_hf_cpu.py reads
/// them). Artifact `samples.jsonl`: energy, iterations and forces
/// [Ha/Bohr] of every sample.
///
/// Checks: the energy (and, with forces=1, the worst force component)
/// against the PySCF pins in pyscf_pins.h for the pinned (variant, size)
/// points; other sizes have no reference and are unverified.
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "../harness/perf.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/methods.h"
#include "pyscf_pins.h"

namespace {
using namespace ATV;
using namespace ATV::cpu::scf;
using namespace atv_perf;

cpu::Frame geometry(const std::string& system, int waters) {
    const bool water = system == "water";
    const int n = water ? 3 * waters : (system == "h3" ? 3 : 2);
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(1000);
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_x)[i] =
            water ? 4.0 * (i / 3) : i * (system == "o2" ? 1.207 : 0.74);
        f.span(kAtom_y)[i] = water ? (i % 3 == 1   ? 0.7572
                                      : i % 3 == 2 ? -0.7572
                                                   : 0)
                                   : 0;
        f.span(kAtom_z)[i] = water ? (i % 3 == 0 ? 0.1173 : -0.4692) : 0;
        f.span(kAtom_atomic_number)[i] =
            water ? (i % 3 == 0 ? 8 : 1) : (system == "o2" ? 8 : 1);
    }
    if (system == "h3") {
        f.span(kAtom_x)[0] = 0;
        f.span(kAtom_x)[1] = 1;
        f.span(kAtom_x)[2] = 0.5;
        f.span(kAtom_y)[2] = std::sqrt(3.0) / 2;
    }
    return f;
}

struct Outcome {
    double energy = 0;
    int iterations = 0;
    std::vector<double> forces; ///< eV/Å, flat
};

template <typename Method>
Outcome solve(Method& mf, cpu::Frame& frame, int threads, double memory,
              bool forces, bool mpi) {
    mf.max_memory_mb = memory;
    mf.mpi = mpi;
    if (threads > 0)
        mf.set_threads(threads);
    mf.init_guess = InitGuess::Hcore;
    mf.tol = 1e-10;
    mf.conv_tol_grad = 1e-8;
    mf.max_iter = 200;
    if constexpr (std::is_same_v<Method, GHF>) {
        mf.guess_spin_rotation = 2 * std::acos(-1.0) / 3;
    } else {
        mf.damping_factor = 0;
        mf.diis_max_vectors = 8;
        mf.diis_start_iter = 1;
    }
    Outcome out;
    if (forces) {
        const GradientResult g = mf.forces(frame);
        for (int i = 0; i < frame.nlocal(); ++i)
            for (int d = 0; d < 3; ++d)
                out.forces.push_back(g.forces(i, d));
    } else {
        mf.run(frame);
    }
    if (!mf.converged())
        throw std::runtime_error("SCF did not converge");
    out.energy = mf.energy();
    out.iterations = mf.iterations();
    return out;
}

Outcome sample(const std::string& method, const std::string& basis_name,
               const std::string& system, int waters, int threads,
               double memory, bool forces, bool mpi) {
    const BasisSet basis =
        basis_name == "def2svp" ? BasisSet::Def2SVP : BasisSet::STO3G;
    auto frame = geometry(system, waters);
    const int na = system == "o2" ? 9 : 1, nb = system == "o2" ? 7 : 1;
    if (method == "rhf") {
        RHF mf(basis);
        return solve(mf, frame, threads, memory, forces, mpi);
    }
    if (method == "uhf") {
        UHF mf(basis, na, nb);
        return solve(mf, frame, threads, memory, forces, mpi);
    }
    if (method == "rohf") {
        ROHF mf(basis, na, nb);
        return solve(mf, frame, threads, memory, forces, mpi);
    }
    GHF mf(basis, system == "h3" ? 3 : 2);
    return solve(mf, frame, threads, memory, forces, mpi);
}

ATV_PERF_CASE(s, {"scf.hf-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "complete CPU HF call (fresh Frame and method per sample)",
                  {"rhf-water-sto3g", "rhf-water-def2svp", "uhf-o2-sto3g",
                   "uhf-o2-def2svp", "rohf-o2-sto3g", "rohf-o2-def2svp",
                   "ghf-h2-sto3g", "ghf-h3-sto3g"},
                  0.03,
                  1e-4}) {
    const std::string variant(s.variant());
    const auto a = variant.find('-'), b = variant.rfind('-');
    const std::string method = variant.substr(0, a);
    const std::string system = variant.substr(a + 1, b - a - 1);
    const std::string basis = variant.substr(b + 1);
    const int waters = system == "water" ? s.size(4) : 1;
    if (waters < 1)
        throw UsageError("--size must be >= 1");
    const double memory = s.param_number("cache_mb", 4000);
    const std::string forces_text = s.param("forces", "0");
    const std::string mpi_text = s.param("mpi", "0");
    if ((forces_text != "0" && forces_text != "1")
        || (mpi_text != "0" && mpi_text != "1") || memory < 0)
        throw UsageError("forces and mpi take 0 or 1; cache_mb >= 0");
    const bool forces = forces_text == "1", mpi = mpi_text == "1";
    if (forces && method == "ghf")
        throw UsageError("GHF has no analytic forces");

    auto call = [&] {
        return sample(method, basis, system, waters, s.threads(), memory,
                      forces, mpi);
    };
    s.warmup([&] { call(); });
    std::vector<Outcome> outcomes;
    s.measure(1, "call", [&] { outcomes.push_back(call()); });
    double iterations = 0;
    for (const auto& o : outcomes)
        iterations += o.iterations;
    s.metric("scf_iterations", iterations, "count");
    s.metric("energy", outcomes.back().energy, "Ha");
    s.artifact("samples.jsonl", [&](std::ostream& out) {
        out << std::setprecision(17);
        for (std::size_t k = 0; k < outcomes.size(); ++k) {
            out << "{\"repeat\":" << k
                << ",\"energy_hartree\":" << outcomes[k].energy
                << ",\"iterations\":" << outcomes[k].iterations;
            if (forces) {
                out << ",\"forces_hartree_per_bohr\":[";
                const auto& f = outcomes[k].forces;
                for (std::size_t i = 0; i < f.size(); ++i)
                    out << (i % 3 ? "," : (i ? "],[" : "["))
                        << units::convert(f[i], units::Force::eVPerAngstrom,
                                          units::Force::HartreePerBohr);
                out << "]]";
            }
            out << "}\n";
        }
    });

    // Every sample solves the same problem: all must agree with the last.
    for (const auto& o : outcomes)
        if (std::abs(o.energy - outcomes.back().energy) > 1e-9)
            throw std::runtime_error("samples disagree on the SCF energy");
    for (const auto& pin : pyscf_pins::hf()) {
        if (pin.variant != variant || pin.waters != waters)
            continue;
        const std::string source = std::string(pyscf_pins::kVersion)
                                   + ", same geometry/basis, SCF converged "
                                     "to 1e-12 Ha (scf/pin_pyscf.py)";
        // 16 STO-3G waters: SCF stopping at 1e-10 leaves ~1e-7 Ha.
        s.check_oracle("energy", outcomes.back().energy, pin.energy_ha,
                       waters >= 16 ? 1e-6 : 1e-8, 0.0, "Ha", source);
        if (forces && !pin.forces_ev_a.empty()) {
            const auto& f = outcomes.back().forces;
            std::size_t worst = 0;
            for (std::size_t k = 0; k < f.size(); ++k)
                if (!(std::abs(f[k] - pin.forces_ev_a[k])
                      <= std::abs(f[worst] - pin.forces_ev_a[worst])))
                    worst = k;
            // 1e-6 Ha/Bohr = 5.1e-5 eV/Å: the gradient threshold 1e-8
            // propagated through the response-free HF gradient.
            s.check_oracle("max_force", f[worst], pin.forces_ev_a[worst],
                           5.2e-5, 0.0, "eV/A", source);
        }
    }
}

} // namespace
