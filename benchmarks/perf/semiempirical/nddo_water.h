/// @file benchmarks/perf/semiempirical/nddo_water.h
/// @brief Shared system and checks of the semiempirical.nddo-forces cases:
///        distorted water clusters (the OpenMOPAC pinned monomer on a 4 Å
///        grid), the prescribed moving-geometry sequence, the Frame/result
///        publication check, the external OpenMOPAC pins of the monomer and
///        the CPU-twin comparison. CUDA-free; included by the CPU and CUDA
///        case files.
#pragma once

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include "../harness/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/semiempirical/nddo_result.h"

namespace atv_perf::nddo_water
{

using Result = ATV::semiempirical::NDDOResult;

/// SCF controls of every case: FP64, neutral closed shell.
constexpr int kMaxIter = 1000;
constexpr double kDensityTol = 1e-10, kEnergyTolEv = 1e-12;

/// The SCF controls of every water benchmark.
template <class Method>
void set_controls(Method& method)
{
    method.set_convergence(kDensityTol, kEnergyTolEv);
    method.set_max_iter(kMaxIter);
}

/// Untimed method calls before a reused method is measured.
constexpr int kWarmCalls = 5;

/// CPU-twin tolerances: the SCF converges the density to 1e-10 and the
/// energy to 1e-12 eV on both backends; CUDA reorders the Fock/density
/// reductions, so agreement is bounded by the SCF convergence propagated to
/// E (1e-6 eV), Mulliken charges (1e-7 e) and analytic forces (1e-5 eV/Å).
constexpr double kTwinEnergyEv = 1e-6, kTwinChargeE = 1e-7, kTwinForceEvA = 1e-5;
constexpr const char* kTwinWhy = "same Hamiltonian, geometry and SCF controls on CPU; bounded by the "
                                 "1e-10 density / 1e-12 eV energy convergence of both solves";

/// `waters` distorted monomers, O (0,0,0), H (.96,0,0), H (-.24,.93,.1) Å,
/// on a 4 Å grid; isolated cell (CUDA molecular NDDO rejects periodic ones).
inline ATV::cpu::Frame water_cluster(int waters)
{
    using namespace ATV;
    cpu::Frame frame(3 * waters);
    constexpr double xyz[3][3] = {{0, 0, 0}, {.96, 0, 0}, {-.24, .93, .1}};
    constexpr int species[3] = {8, 1, 1};
    constexpr double masses[3] = {15.999, 1.008, 1.008};
    for (int w = 0; w < waters; ++w)
    {
        const int layer = w / 16;
        for (int a = 0; a < 3; ++a)
        {
            const int i = 3 * w + a;
            frame.span(kAtom_atomic_number)[i] = species[a];
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_mass)[i] = masses[a];
            frame.span(kAtom_x)[i] = xyz[a][0] + 4 * (w % 4);
            frame.span(kAtom_y)[i] = xyz[a][1] + 4 * ((w / 4) % 4);
            frame.span(kAtom_z)[i] = xyz[a][2] + 4 * layer;
        }
    }
    return frame;
}

/// Geometry of step `step` of the prescribed moving sequence (step 0 is
/// the original geometry): H1.x += .002 sin(.2 s), H2.y += .002 sin(.17 s),
/// H2.z += .001 sin(.11 s) Å. Not integrated dynamics.
inline void moving_geometry(ATV::cpu::Frame& frame, int step)
{
    using namespace ATV;
    for (int w = 0; w < frame.nlocal() / 3; ++w)
    {
        const int layer = w / 16;
        frame.span(kAtom_x)[3 * w + 1] = .96 + 4 * (w % 4) + .002 * std::sin(.2 * step);
        frame.span(kAtom_y)[3 * w + 2] = .93 + 4 * ((w / 4) % 4) + .002 * std::sin(.17 * step);
        frame.span(kAtom_z)[3 * w + 2] = .1 + 4 * layer + .001 * std::sin(.11 * step);
    }
}

/// The method of a variant ("am1", "rm1-moving", ...).
inline std::string_view method_of(std::string_view variant) { return variant.substr(0, variant.find('-')); }
/// Whether a variant moves the geometry between calls.
inline bool moving(std::string_view variant)
{
    return variant.size() > 7 && variant.substr(variant.size() - 7) == "-moving";
}

/// Throws unless the solve converged and E, q and F on the Frame equal
/// the returned result (the public publication contract).
inline void check_publication(const Result& r, const ATV::cpu::Frame& frame)
{
    using namespace ATV;
    const auto n = static_cast<std::size_t>(frame.nlocal());
    if (!r.converged || r.iterations <= 0 || !std::isfinite(r.total_energy_ev) || r.mulliken_charges.size() != n ||
        r.forces_ev_a.size() != 3 * n)
        throw std::runtime_error("invalid or unconverged NDDO result");
    if (!(std::abs(frame.meta.get(kEnergy) - r.total_energy_ev) <= 1e-9))
        throw std::runtime_error("Frame/result energy publication mismatch");
    for (std::size_t i = 0; i < n; ++i)
    {
        if (!(std::abs(frame.span(kAtom_charge)[i] - r.mulliken_charges[i]) <= 1e-12))
            throw std::runtime_error("Frame/result charge publication mismatch");
        const double f[] = {frame.span(kAtom_fx)[i], frame.span(kAtom_fy)[i], frame.span(kAtom_fz)[i]};
        for (int d = 0; d < 3; ++d)
        {
            if (!(std::abs(f[d] - r.forces_ev_a[3 * i + d]) <= 1e-7))
                throw std::runtime_error("Frame/result force publication mismatch");
        }
    }
}

/// Throws unless an energy call (run(), no forces) converged and E and q
/// on the Frame equal the returned result.
inline void check_energy_publication(const Result& r, const ATV::cpu::Frame& frame)
{
    using namespace ATV;
    const auto n = static_cast<std::size_t>(frame.nlocal());
    if (!r.converged || r.iterations <= 0 || !std::isfinite(r.total_energy_ev) || r.mulliken_charges.size() != n)
        throw std::runtime_error("invalid or unconverged NDDO result");
    if (!(std::abs(frame.meta.get(kEnergy) - r.total_energy_ev) <= 1e-9))
        throw std::runtime_error("Frame/result energy publication mismatch");
    for (std::size_t i = 0; i < n; ++i)
    {
        if (!(std::abs(frame.span(kAtom_charge)[i] - r.mulliken_charges[i]) <= 1e-12))
            throw std::runtime_error("Frame/result charge publication mismatch");
    }
}

/// Records one check on the component with the largest |v - ref|: every
/// component is within atol iff that one is.
inline void check_vector(Session& s, std::string_view name, bool oracle, std::span<const double> v,
                         std::span<const double> ref, double atol, std::string_view unit, std::string_view why)
{
    if (v.size() != ref.size() || v.empty())
        throw std::runtime_error(std::string(name) + ": vector sizes differ");
    std::size_t worst = 0;
    for (std::size_t i = 0; i < v.size(); ++i)
    {
        if (!(std::abs(v[i] - ref[i]) <= std::abs(v[worst] - ref[worst])))
            worst = i;
    }
    if (oracle)
    {
        s.check_oracle(name, v[worst], ref[worst], atol, 0.0, unit, why);
    }
    else
    {
        s.check_cpu_twin(name, v[worst], ref[worst], atol, 0.0, unit, why);
    }
}

/// E, worst charge and (when both carry forces) worst force component
/// against the CPU result.
inline void check_twin(Session& s, const Result& r, const Result& cpu, std::string_view why = kTwinWhy)
{
    s.check_cpu_twin("energy", r.total_energy_ev, cpu.total_energy_ev, kTwinEnergyEv, 0.0, "eV", why);
    check_vector(s, "max_charge", false, r.mulliken_charges, cpu.mulliken_charges, kTwinChargeE, "e", why);
    if (!r.forces_ev_a.empty() && !cpu.forces_ev_a.empty())
        check_vector(s, "max_force", false, r.forces_ev_a, cpu.forces_ev_a, kTwinForceEvA, "eV/A", why);
}

/// Twin of a reused CPU method: a fresh method (Hcore guess, no history)
/// at the same geometry must converge to the same SCF solution.
constexpr const char* kColdRestartWhy = "fresh CPU method at the same geometry (Hcore guess, no reused density): "
                                        "the reused-guess solve must reach the same SCF solution, bounded by the "
                                        "1e-10 density / 1e-12 eV energy convergence of both solves";

/// |sum of Mulliken charges| of a neutral closed-shell solve: NDDO's
/// q_A = Z_A - sum P_mumu, so the sum is Z_total - N_electrons = 0 up to the
/// density convergence.
inline void check_neutral(Session& s, const Result& r)
{
    double q = 0;
    for (const double c : r.mulliken_charges)
        q += c;
    s.check_invariant("net_charge", q, 1e-8, "e",
                      "neutral closed shell: the Mulliken charges sum to "
                      "Z_total - N_electrons = 0; 1e-8 e covers the 1e-10 "
                      "density convergence over all orbitals");
}

/// Translational invariance and the energy gradient: |sum F| and the
/// largest force component against a central finite difference of the
/// energy (h = 1e-4 Å, fresh methods). @p energy returns E [eV] of a
/// geometry.
template <class EnergyAt>
void check_force_invariants(Session& s, const Result& r, const ATV::cpu::Frame& frame, EnergyAt&& energy)
{
    using namespace ATV;
    double net[3] = {};
    std::size_t big = 0;
    for (std::size_t k = 0; k < r.forces_ev_a.size(); ++k)
    {
        net[k % 3] += r.forces_ev_a[k];
        if (std::abs(r.forces_ev_a[k]) > std::abs(r.forces_ev_a[big]))
            big = k;
    }
    s.check_invariant("net_force", std::max({std::abs(net[0]), std::abs(net[1]), std::abs(net[2])}), 1e-6, "eV/A",
                      "an isolated molecule's energy is translation invariant, so the "
                      "analytic forces sum to zero (pairwise equal and opposite terms)");
    constexpr double h = 1e-4;
    const int atom = static_cast<int>(big / 3);
    const int axis = static_cast<int>(big % 3);
    auto displaced = [&](double d) {
        cpu::Frame f = frame;
        auto x = axis == 0 ? f.span(kAtom_x) : axis == 1 ? f.span(kAtom_y) : f.span(kAtom_z);
        x[atom] += d;
        return energy(f);
    };
    const double fd = -(displaced(h) - displaced(-h)) / (2 * h);
    s.check_invariant("fd_force", r.forces_ev_a[big] - fd, 1e-5, "eV/A",
                      "largest analytic force component minus a central difference of the "
                      "SCF energy (h = 1e-4 A): truncation ~h^2 F''' and 1e-12 eV SCF noise "
                      "/ 2h stay below 1e-6 eV/A; a force that is not the gradient fails");
}

/// Executed OpenMOPAC 23.2.5 pins of the distorted water monomer (no OLDCON;
/// AUX/DISP output).
struct Pin
{
    double energy_ev;
    double charges[3];
    double forces[9]; ///< eV/Å, flat Cartesian
};

inline const Pin& pin(std::string_view method)
{
    static constexpr Pin am1{-348.56200724457074,
                             {-0.38533744728156, 0.19230579459317, 0.19303165268838},
                             {-0.1703189427360047, 0.08528675280672224, 0.009170629056145156, 0.027718017848574316,
                              0.09345834965479423, 0.010049284941969187, 0.1426009248769363, -0.1787451023674337,
                              -0.019219913998665066}};
    static constexpr Pin rm1{-345.569010265186,
                             {-0.37160586077324, 0.18547955047946, 0.18612631029378},
                             {-0.00840153347781067, 0.26683654084536207, 0.028692111584403705, -0.19440902177406577,
                              0.10381085564503859, 0.011162457651535769, 0.2028105553600352, -0.3706473962953056,
                              -0.039854569237088626}};
    static constexpr Pin mndo{-351.4007012981908,
                              {-0.31799186774882, 0.15878645017323, 0.1592054175756},
                              {0.7720679063538695, 1.3609478705234312, 0.1463384933231273, -0.8863284806490582,
                               -0.18363764541007102, -0.019745983141918128, 0.11426057476499982, -1.1773102244936742,
                               -0.12659251018485174}};
    static constexpr Pin pm3{-324.89413759945705,
                             {-0.35058582359021, 0.17531187496139, 0.17527394862881},
                             {0.45019980305483115, 0.9266817693287539, 0.09964321634470112, -0.38127617413867737,
                              -0.23875219378411033, -0.025672278960443416, -0.06892362871745074, -0.6879295751825489,
                              -0.07397093738638688}};
    if (method == "am1")
        return am1;
    if (method == "rm1")
        return rm1;
    if (method == "mndo")
        return mndo;
    if (method == "pm3")
        return pm3;
    throw std::invalid_argument("no OpenMOPAC pin for method " + std::string(method));
}

/// The monomer (size 1) at the original geometry against OpenMOPAC, with
/// the pins' own tolerances (1e-6 eV, 1e-7 e, 1e-5 eV/Å).
inline void check_pin(Session& s, const Result& r, std::string_view method)
{
    const auto& p = pin(method);
    const std::string source = "OpenMOPAC 23.2.5 " + std::string(method) + " distorted water";
    s.check_oracle("mopac_energy", r.total_energy_ev, p.energy_ev, 1e-6, 0.0, "eV", source);
    check_vector(s, "mopac_max_charge", true, r.mulliken_charges, p.charges, 1e-7, "e", source);
    check_vector(s, "mopac_max_force", true, r.forces_ev_a, p.forces, 1e-5, "eV/A", source);
}

/// The cases time single-threaded solves; refuse anything else.
inline void require_single_thread(const Session& s)
{
    if (s.threads() != 1)
    {
        throw UsageError("the NDDO cases time single-threaded solves: run with "
                         "--threads 1");
    }
}

/// Calls @p f.template operator()<M>() with M the class of @p method.
template <class Am1, class Rm1, class Mndo, class Pm3, class F>
void with_method(std::string_view method, F&& f)
{
    if (method == "am1")
    {
        f.template operator()<Am1>();
    }
    else if (method == "rm1")
    {
        f.template operator()<Rm1>();
    }
    else if (method == "mndo")
    {
        f.template operator()<Mndo>();
    }
    else if (method == "pm3")
    {
        f.template operator()<Pm3>();
    }
    else
    {
        throw std::invalid_argument("unknown NDDO method " + std::string(method));
    }
}

} // namespace atv_perf::nddo_water
