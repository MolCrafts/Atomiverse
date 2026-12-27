#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/task/internal/potential_builders.h"
#include "atomiverse/cpu/vibration/hessian_result.h"
#include "frame_guards.h"
#include "molpy_frame_bridge.h"
#include <nanobind/stl/string.h>

namespace ATV::python {

// Both presets evaluate a private frame. Never export the imported copy back
// to molpy, which would replace caller columns even for a read-only analysis.
template <class Driver>
struct HessianHandle {
    Driver driver;
    bool requires_charge = false;

    template <class... Args>
    HessianHandle(double temperature, double pressure, int multiplicity,
                  int symmetry, Args&&... paths)
        : driver(temperature, pressure, multiplicity, symmetry,
                 std::forward<Args>(paths)...) {}
    HessianHandle(const HessianHandle&) = delete;
    HessianHandle& operator=(const HessianHandle&) = delete;

    cpu::vib::HessianResult run(nb::object frame_obj) {
        auto fref = borrow_molpy_frame(frame_obj);
        if (requires_charge && !has_molpy_column(*fref, "atoms", "charge"))
            throw std::runtime_error("Coulomb Hessian requires atoms.charge");
        auto work = cpu::from_molpy_for_run(*fref, driver.units().name());
        nb::gil_scoped_release release;
        if (!built_) {
            driver.build();
            built_ = true;
        }
        auto result = driver.run(work);
        ran_ = true;
        return result;
    }

    cpu::vib::HessianResult last_result() const {
        if (!ran_)
            throw std::runtime_error(
                "last_result(): no vibrational analysis has run yet on this "
                "Hessian. Call run(frame) first — it returns the same object.");
        return driver.last_result();
    }

    /// @brief Refuse a configuration change once the analysis has run.
    ///
    /// `Driver::build()` consumes its pending list, so the plan is compiled
    /// exactly once (on the first `run()`); a setter called afterwards could
    /// not reach it. Failing loud beats silently doing nothing.
    ///
    /// @param setter Name of the setter being refused, for the message.
    /// @throws std::runtime_error once `run()` has completed.
    void require_configurable_(const char* setter) const {
        if (built_)
            throw std::runtime_error(
                std::string(setter)
                + ": this Hessian has already run and the execution plan is "
                  "compiled once, so the change would silently do nothing. "
                  "Configure the driver fully before the first run(); a "
                  "different configuration means a new Hessian object.");
    }

  private:
    bool built_ = false; ///< Has the execution plan been compiled?
    bool ran_ = false;   ///< Has a run() completed at least once?
};

template <class Bond, class Angle, class Coul, class Handle>
void bind_hessian_forces(nb::class_<Handle>& cls) {
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::BondHarmonicParams& p) {
            self.require_configurable_("set_evaluator");
            self.driver.set_evaluator(Bond{p.K, p.r0});
        },
        nb::arg("comp"), "Append harmonic bonds from the frame topology.");
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::AngleHarmonicParams& p) {
            self.require_configurable_("set_evaluator");
            self.driver.set_evaluator(Angle{p.K, p.theta0});
        },
        nb::arg("comp"), "Append harmonic angles from the frame topology.");
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::CoulLongParams& p) {
            self.require_configurable_("set_evaluator");
            self.driver.set_evaluator(
                cpu::task::internal::make_coul_long<Coul>(p));
            self.requires_charge = true;
        },
        nb::arg("comp"),
        "Append real-space Coulomb forces. Match alpha to KSpaceEwald.");
}

#ifdef ATV_HAS_KSPACE
template <class Ewald, class Handle>
void bind_hessian_ewald(nb::class_<Handle>& cls) {
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::KSpaceEwaldParams& p) {
            self.require_configurable_("set_evaluator");
            self.driver.set_evaluator(Ewald{p.alpha, p.accuracy});
            self.requires_charge = true;
        },
        nb::arg("comp"), "Append reciprocal Ewald forces at fixed cell.");
}
#endif
} // namespace ATV::python
