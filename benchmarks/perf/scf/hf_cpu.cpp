/// @file benchmarks/perf/scf/hf_cpu.cpp
/// @brief scf.rhf-cpu, scf.uhf-cpu, scf.rohf-cpu and scf.ghf-cpu: complete CPU
///        HF calls; each sample builds a fresh Frame and method and runs the SCF (or the
///        analytic forces with --param forces=1).
///
/// Variant SYSTEM-BASIS. Systems: `water` (a chain of --size waters
/// 4 Å apart, default 4), `o2` (triplet, 1.207 Å), `h2` (0.74 Å), `h3` (unit
/// equilateral triangle; GHF from a non-collinear guess). Bases sto3g
/// (Cartesian) and def2svp. GHF cfmm-631g uses --size equilateral H3
/// fragments (1.4 Å sides, 40 Å apart), 6-31G, rotation π/3 per AO,
/// CFMM order 10, streaming by default, 1e-11 Ha and 1e-8 residual.
/// atv_perf run --case scf.ghf-cpu --variant cfmm-631g --size 16 --threads 1 --param cache_mb=0
/// 48 H, 96 spatial AOs, AMD EPYC 9655, one thread, best of five alternating solves after warm-up:
/// native 2.00756 s, Python calc_energy 2.02031 s, direct PySCF 2.15.1 GHF.kernel 10.9270 s
/// including Hcore guess, NORMALIZE_GTO=False, max_memory=0, direct_scf_tol=1e-13.
/// Options: --param cache_mb=MB (exact-J/K cache
/// budget, default 4000; 0 streams), --param forces=1, --param mpi=1
/// (collective J/K when atv_perf runs under mpiexec). Hcore guess throughout.
/// Other variants use energy 1e-10 and gradient 1e-8. GHF on H2/H3 uses
/// its default damping and DIIS, with spin rotation 0 or 2π/3 respectively.
/// With ATV_LOG_LEVEL=debug the engine logs its
/// exact-J/K build, J/K and SCF-loop phases. Artifact `samples.jsonl`: energy, iterations and forces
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

#include "../core/perf.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/methods.h"
#include "pyscf_pins.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
using namespace atv_perf;

cpu::Frame geometry(const std::string& system, int waters)
{
    if (system == "cfmm")
    {
        cpu::Frame frame(3 * waters);
        frame.box = cpu::Box::cubic(100.0 * waters);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            const int fragment = i / 3;
            frame.span(kAtom_atomic_number)[i] = 1;
            frame.span(kAtom_x)[i] = i % 3 == 2 ? 0.7 : 1.4 * (i % 3);
            frame.span(kAtom_y)[i] = i % 3 == 2 ? 0.7 * std::numbers::sqrt3 : 0;
            frame.span(kAtom_z)[i] = 40.0 * fragment;
        }
        return frame;
    }
    const bool water = system == "water";
    const int n = water ? 3 * waters : (system == "h3" ? 3 : 2);
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(1000);
    for (int i = 0; i < n; ++i)
    {
        const int molecule = i / 3;
        f.span(kAtom_x)[i] = water ? 4.0 * molecule : i * (system == "o2" ? 1.207 : 0.74);
        f.span(kAtom_y)[i] = water ? (i % 3 == 1 ? 0.7572 : i % 3 == 2 ? -0.7572 : 0) : 0;
        f.span(kAtom_z)[i] = water ? (i % 3 == 0 ? 0.1173 : -0.4692) : 0;
        f.span(kAtom_atomic_number)[i] = water ? (i % 3 == 0 ? 8 : 1) : (system == "o2" ? 8 : 1);
    }
    if (system == "h3")
    {
        f.span(kAtom_x)[0] = 0;
        f.span(kAtom_x)[1] = 1;
        f.span(kAtom_x)[2] = 0.5;
        f.span(kAtom_y)[2] = std::numbers::sqrt3 / 2;
    }
    return f;
}

struct Outcome
{
    double energy = 0;
    int iterations = 0;
    std::vector<double> forces; ///< eV/Å, flat
};

template <typename Method>
Outcome solve(Method& mf, cpu::Frame& frame, int threads, double memory, bool forces, bool mpi)
{
    mf.set_max_memory_mb(memory);
    mf.set_mpi(mpi);
    if (threads > 0)
        mf.set_threads(threads);
    mf.set_convergence(1e-10, 1e-8);
    mf.set_max_iter(200);
    mf.set_init_guess(InitGuess::Hcore);
    if constexpr (std::is_same_v<Method, GHF>)
    {
        if (mf.coulomb() == Coulomb::CFMM)
        {
            mf.set_convergence(1e-11, 1e-8);
            mf.set_guess_spin_rotation(std::numbers::pi / 3);
            mf.set_damping(0);
            mf.set_diis(8, 0);
        }
        else
        {
            mf.set_guess_spin_rotation(mf.n_electrons() == 3 ? 2 * std::acos(-1.0) / 3 : 0.0);
        }
    }
    else
    {
        mf.set_diis(8, 1);
        mf.set_damping(0);
    }
    Outcome out;
    if (forces)
    {
        const GradientResult g = mf.calc_forces(frame);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            for (int d = 0; d < 3; ++d)
                out.forces.push_back(g.forces(i, d));
        }
    }
    else
    {
        mf.calc_energy(frame);
    }
    if (!mf.converged())
        throw std::runtime_error("SCF did not converge");
    out.energy = mf.energy();
    out.iterations = mf.iterations();
    return out;
}

Outcome sample(Session& session, const std::string& method, const std::string& basis_name, const std::string& system,
               int waters, double memory, bool forces, bool mpi)
{
    const int threads = session.threads();
    const BasisSet basis = basis_name == "631g"      ? BasisSet::Pople631G
                           : basis_name == "def2svp" ? BasisSet::Def2SVP
                                                     : BasisSet::STO3G;
    auto frame = geometry(system, waters);
    const int na = system == "o2" ? 9 : 1;
    const int nb = system == "o2" ? 7 : 1;
    if (method == "rhf")
    {
        RHF mf(basis);
        return solve(mf, frame, threads, memory, forces, mpi);
    }
    if (method == "uhf")
    {
        UHF mf(basis, na, nb);
        return solve(mf, frame, threads, memory, forces, mpi);
    }
    if (method == "rohf")
    {
        ROHF mf(basis, na, nb);
        return solve(mf, frame, threads, memory, forces, mpi);
    }
    GHF mf(basis, frame.nlocal());
    if (system == "cfmm")
        mf.set_coulomb(Coulomb::CFMM);
    // A fresh driver lives for one sample. Capture its profile before destruction.
    if (session.timing() != ProfileLevel::off)
        mf.enable_profiling(session.timing());
    auto outcome = solve(mf, frame, threads, memory, forces, mpi);
    session.attach(mf);
    return outcome;
}

void check_samples(Session& s, const std::vector<Outcome>& outcomes, const std::string& method,
                   const std::string& variant, int waters, bool forces)
{
    const bool cfmm = variant == "cfmm-631g";
    // Every sample solves the same problem: all must agree with the last.
    for (const auto& o : outcomes)
    {
        if (std::abs(o.energy - outcomes.back().energy) > 1e-9)
            throw std::runtime_error("samples disagree on the SCF energy");
    }
    std::string pinned = method;
    pinned.append("-").append(variant);
    for (const auto& pin : pyscf_pins::hf())
    {
        if (pin.variant != pinned || pin.waters != waters)
            continue;
        const std::string source = cfmm ? "PySCF 2.15.1 direct GHF, 6-31G, 1e-11 Ha, gradient 1e-8"
                                        : std::string(pyscf_pins::kVersion) + ", same geometry/basis, SCF converged "
                                                                              "to 1e-12 Ha";
        // 16 STO-3G waters: SCF stopping at 1e-10 leaves ~1e-7 Ha.
        s.check_oracle("energy", outcomes.back().energy, pin.energy_ha, !cfmm && waters >= 16 ? 1e-6 : 1e-8, 0.0, "Ha",
                       source);
        if (forces && !pin.forces_ev_a.empty())
        {
            const auto& f = outcomes.back().forces;
            std::size_t worst = 0;
            for (std::size_t k = 0; k < f.size(); ++k)
            {
                if (!(std::abs(f[k] - pin.forces_ev_a[k]) <= std::abs(f[worst] - pin.forces_ev_a[worst])))
                    worst = k;
            }
            // 1e-6 Ha/Bohr = 5.1e-5 eV/Å: the gradient threshold 1e-8
            // propagated through the response-free HF gradient.
            s.check_oracle("max_force", f[worst], pin.forces_ev_a[worst], 5.2e-5, 0.0, "eV/A", source);
        }
    }
}

/// The case of one method; its variants are SYSTEM-BASIS.
void measure(Session& s, const std::string& method)
{
    const std::string variant(s.variant());
    const auto dash = variant.find('-');
    const std::string system = variant.substr(0, dash);
    const std::string basis = variant.substr(dash + 1);
    const bool cfmm = system == "cfmm";
    const int waters = (cfmm || system == "water") ? s.size(cfmm ? 16 : 4) : 1;
    if (cfmm && waters % 2 != 0)
        throw UsageError("cfmm-631g requires an even number of fragments");
    if (waters < 1)
        throw UsageError("--size must be >= 1");
    const double memory = s.param_number("cache_mb", cfmm ? 0 : 4000);
    const std::string forces_text = s.param("forces", "0");
    const std::string mpi_text = s.param("mpi", "0");
    if ((forces_text != "0" && forces_text != "1") || (mpi_text != "0" && mpi_text != "1") || memory < 0)
        throw UsageError("forces and mpi take 0 or 1; cache_mb >= 0");
    const bool forces = forces_text == "1";
    const bool mpi = mpi_text == "1";

    auto call = [&] { return sample(s, method, basis, system, waters, memory, forces, mpi); };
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
        for (std::size_t k = 0; k < outcomes.size(); ++k)
        {
            out << "{\"repeat\":" << k << ",\"energy_hartree\":" << outcomes[k].energy
                << ",\"iterations\":" << outcomes[k].iterations;
            if (forces)
            {
                out << ",\"forces_hartree_per_bohr\":[";
                const auto& f = outcomes[k].forces;
                for (std::size_t i = 0; i < f.size(); ++i)
                {
                    out << (i % 3 ? "," : (i ? "],[" : "["))
                        << units::convert(f[i], units::Force::eVPerAngstrom, units::Force::HartreePerBohr);
                }
                out << "]]";
            }
            out << "}\n";
        }
    });

    check_samples(s, outcomes, method, variant, waters, forces);
}

ATV_PERF_CASE(s, {"scf.rhf-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "complete CPU RHF call (fresh Frame and method per sample)",
                  {"water-sto3g", "water-def2svp"},
                  0.03,
                  1e-4})
{
    measure(s, "rhf");
}

ATV_PERF_CASE(s, {"scf.uhf-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "complete CPU UHF call (fresh Frame and method per sample)",
                  {"o2-sto3g", "o2-def2svp"},
                  0.03,
                  1e-4})
{
    measure(s, "uhf");
}

ATV_PERF_CASE(s, {"scf.rohf-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "complete CPU ROHF call (fresh Frame and method per sample)",
                  {"o2-sto3g", "o2-def2svp"},
                  0.03,
                  1e-4})
{
    measure(s, "rohf");
}

ATV_PERF_CASE(s, {"scf.ghf-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "complete CPU GHF call (fresh Frame and method per sample)",
                  {"h2-sto3g", "h3-sto3g", "cfmm-631g"},
                  0.03,
                  1e-4})
{
    measure(s, "ghf");
}

} // namespace
