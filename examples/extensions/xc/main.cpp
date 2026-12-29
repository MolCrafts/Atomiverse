#include "atomiverse/core/units.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cpu/units/frame.h"
#include "pins.h"
#include "scaled_slater.h"
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#ifdef ATV_HAS_MD
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#endif
#ifdef ATV_HAS_MINIMIZER
#include "atomiverse/cpu/minimize/fire.h"
#include "atomiverse/cpu/minimize/minimize.h"
#endif

using namespace ATV;

namespace
{
void place(cpu::Frame& frame, bool water)
{
    constexpr double xyz[3][3] = {{0, 0, 0.1173}, {0, 0.7572, -0.4692}, {0, -0.7572, -0.4692}};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_x)[i] = water ? xyz[i][0] : 0;
        frame.span(kAtom_y)[i] = water ? xyz[i][1] : 0;
        frame.span(kAtom_z)[i] = water ? xyz[i][2] : static_cast<double>(i);
    }
}

double energy_pin(bool water) { return water ? xc_example::water_energy : xc_example::h2plus_energy; }

void configure(auto& method)
{
    method.set_convergence(1e-12);
    method.set_max_iter(150);
    method.set_grid(cpu::scf::GridLevel::Fine);
}

void verify(const auto& method, const cpu::Frame& frame, bool water, bool with_forces = true)
{
    const double want = energy_pin(water);
    const int n = frame.nlocal();
    const double energy = frame.meta.get(kEnergy) / units::kHartreeInEv;
    if (!method.converged() || !std::isfinite(energy) || std::abs(energy - want) > xc_example::energy_tol)
    {
        std::fprintf(stderr, "FAIL E got=%.14f want=%.14f tol=%.1e Ha\n", energy, want, xc_example::energy_tol);
        throw std::runtime_error("energy/convergence");
    }
    if (!with_forces)
    {
        std::printf("PASS %s E=%.14f Ha (energy request)\n", std::string(method.name()).c_str(), energy);
        return;
    }
    auto fx = frame.span(kAtom_fx);
    auto fy = frame.span(kAtom_fy);
    auto fz = frame.span(kAtom_fz);
    for (int i = 0; i < n; ++i)
    {
        for (int d = 0; d < 3; ++d)
        {
            const double grad = -(d == 0 ? fx[i] : d == 1 ? fy[i] : fz[i]) / units::kHartreePerBohrInEvPerAngstrom;
            const double ref = water ? xc_example::water_gradient[i][d] : xc_example::h2plus_gradient[i][d];
            if (!std::isfinite(grad) || std::abs(grad - ref) > xc_example::gradient_tol)
            {
                std::fprintf(stderr,
                             "FAIL gradient(%d,%d) got=%.14f "
                             "want=%.14f tol=%.1e Ha/Bohr\n",
                             i, d, grad, ref, xc_example::gradient_tol);
                throw std::runtime_error("force pin");
            }
        }
    }
    std::printf("PASS %s E=%.14f Ha; all %d force components\n", std::string(method.name()).c_str(), energy, 3 * n);
}

void check_energy_requests(auto& method, cpu::Frame& frame, bool water)
{
    const double want = energy_pin(water);
    frame.span(kAtom_fx)[0] = 17;
    method.calc_energy(frame);
    verify(method, frame, water, false);
    if (frame.span(kAtom_fx)[0] != 17)
        throw std::runtime_error("run() changed an unrequested force");
    // A const-Frame energy request preserves caller-owned results.
    frame.meta.get(kEnergy) = 123;
    frame.span(kAtom_fx)[0] = 17;
    method.calc_energy(static_cast<const cpu::Frame&>(frame));
    if (frame.meta.get(kEnergy) != 123 || frame.span(kAtom_fx)[0] != 17 ||
        std::abs(method.energy() - want) > xc_example::energy_tol)
        throw std::runtime_error("energy-only output preservation");
    // An unsupported request fails before changing those outputs; retry
    // on the same method uses its original immutable provider.
    method.set_exact_exchange(0.25);
    bool rejected = false;
    try
    {
        method.calc_energy(frame);
    }
    catch (const std::invalid_argument&)
    {
        rejected = true;
    }
    if (!rejected || frame.meta.get(kEnergy) != 123 || frame.span(kAtom_fx)[0] != 17)
        throw std::runtime_error("unsupported request did not fail atomically");
    method.set_exact_exchange(0); // explicit zero is still semi-local
}

void check_forces(auto& method, cpu::Frame& frame, bool water)
{
    auto forces = method.calc_forces(frame);
    verify(method, frame, water);
    if (forces.forces.shape()[0] != static_cast<std::size_t>(frame.nlocal()))
        throw std::runtime_error("force result shape");
    method.set_exact_exchange({});
    // Same concrete SCF loop, nested in the existing one-pass Driver.
    {
        cpu::Evaluate evaluator;
        evaluator.set_units("metal");
        evaluator.on(evaluate::Phase::evaluate).add_ref(method);
        evaluator.build();
        evaluator.run(frame);
        verify(method, frame, water);
        evaluator.run(frame); // continuation must not double accumulation
        verify(method, frame, water);
    }
    const double z = frame.span(kAtom_z)[1];
    frame.span(kAtom_z)[1] += 0.01;
    method.calc_energy(frame);
    if (!method.converged())
        throw std::runtime_error("geometry refresh");
    frame.span(kAtom_z)[1] = z;
    frame.box = cpu::Box::cubic(22);
    method.calc_forces(frame);
    verify(method, frame, water);
}

void check_drivers([[maybe_unused]] auto& method, [[maybe_unused]] cpu::Frame& frame)
{
#ifdef ATV_HAS_MD
    {
        cpu::md::MD dynamics;
        dynamics.set_units("metal");
        dynamics.set_integrator(cpu::md::VelocityVerlet{0.02});
        dynamics.on(md::Phase::force).add_ref(method);
        dynamics.build();
        dynamics.run(frame, 2);
        dynamics.run(frame, 1);
        if (!method.converged() || !std::isfinite(frame.meta.get(kEnergy)))
            throw std::runtime_error("MD continuation");
    }
#endif
#ifdef ATV_HAS_MINIMIZER
    {
        cpu::minimizer::Minimize optimizer;
        optimizer.set_units("metal");
        optimizer.set_optimizer(cpu::minimizer::FIRE{});
        optimizer.on(minimizer::Phase::force).add_ref(method);
        optimizer.build();
        optimizer.run(frame, 3);
        if (!method.converged() || !std::isfinite(frame.meta.get(kEnergy)))
            throw std::runtime_error("Minimize composition");
    }
#endif
}

void check(auto& method, auto peer, cpu::Frame& frame, bool water)
{
    configure(method);
    check_energy_requests(method, frame, water);
    check_forces(method, frame, water);
    check_drivers(method, frame);
    place(frame, water); // the drivers moved the atoms
    method.calc_forces(frame);
    verify(method, frame, water);
    configure(peer);
    peer.calc_energy(frame);
    if (!peer.converged() || std::abs(peer.energy() - energy_pin(water)) > xc_example::energy_tol)
        throw std::runtime_error("shared provider contaminated an independent method");
    method.calc_forces(frame);
    verify(method, frame, water);
}
} // namespace

// This executable is also usable one system at a time for an installed consumer.
int main(int argc, char** argv)
{
    try
    {
        const bool water = argc < 2 || std::string(argv[1]) == "water";
        cpu::Frame frame(water ? 3 : 2);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            frame.span(kAtom_atomic_number)[i] = water && i == 0 ? 8 : 1;
            frame.span(kAtom_mass)[i] = water && i == 0 ? 15.999 : 1.008;
        }
        place(frame, water);
        frame.box = cpu::Box::cubic(20);
        units::annotate(frame, "metal"); // eV and Å, the units of the drivers
        auto xc = std::make_shared<const xc_example::ScaledSlater>();
        if (water)
        {
            cpu::scf::RKS rks(cpu::scf::BasisSet::STO3G, xc);
            check(rks, cpu::scf::RKS(cpu::scf::BasisSet::STO3G, xc), frame, water);
        }
        else
        {
            cpu::scf::UKS uks(cpu::scf::BasisSet::STO3G, 1, 0, xc, 1);
            check(uks, cpu::scf::UKS(cpu::scf::BasisSet::STO3G, 1, 0, xc, 1), frame, water);
        }
        return 0;
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
