#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/task/internal/potential_builders.h"
#include "atomiverse/cpu/vibration/hessian_result.h"
#include "cartesian_hessian.h"
#include "frame_guards.h"
#include "molpy_frame_bridge.h"
#include "search_frame.h"
#include <nanobind/stl/string.h>

namespace ATV::python
{

// Both presets evaluate a private frame. Never export the imported copy back
// to molpy, which would replace caller columns even for a read-only analysis.
template <class Driver>
struct HessianHandle
{
    template <class... Args>
    HessianHandle(double temperature, double pressure, int multiplicity, int symmetry, Args&&... paths)
        : driver_(temperature, pressure, multiplicity, symmetry, std::forward<Args>(paths)...)
    {
    }
    ~HessianHandle() = default;
    HessianHandle(const HessianHandle&) = delete;
    HessianHandle& operator=(const HessianHandle&) = delete;

    /// @brief The driver this handle runs.
    [[nodiscard]] Driver& driver() { return driver_; }
    /// @brief Refuse a Frame that has no charge column.
    void require_charge() { requires_charge_ = true; }

    cpu::vib::HessianResult run(const nb::object& frame_obj) { return finite_difference_<false>(frame_obj); }

    cpu::vib::PartialHessianResult run_partial(const nb::object& frame_obj)
        requires requires(Driver& d, cpu::Frame& f) { d.run_partial(f); }
    {
        return finite_difference_<true>(frame_obj);
    }

  private:
    cpu::Frame molecular_frame_(const molrs::FrameRef& ref)
    {
        if constexpr (requires(Driver& d, cpu::Frame& f) { d.run_partial(f); })
        {
            if (has_molpy_column(ref, "atoms", "fixed") || molrs::frame_has_block(ref, "fixed_axes"))
                return import_search_frame(ref);
        }
        return cpu::from_molpy_for_run(ref, driver_.units().name());
    }

    template <bool Partial>
    auto finite_difference_(const nb::object& frame_obj)
    {
        auto fref = borrow_molpy_frame(frame_obj);
        if (requires_charge_ && !has_molpy_column(*fref, "atoms", "charge"))
            throw std::runtime_error("Coulomb Hessian requires atoms.charge");
        auto work = Partial ? import_search_frame(*fref) : molecular_frame_(*fref);
        nb::gil_scoped_release release;
        if (!built_)
        {
            driver_.build();
            built_ = true;
        }
        if constexpr (Partial)
        {
            return driver_.run_partial(work);
        }
        else
        {
            auto result = driver_.run(work);
            ran_ = true;
            return result;
        }
    }

  public:
    /// @brief Project and diagonalize supplied curvature without building the force plan.
    /// @param frame_obj Geometry and atomic numbers on a molpy.Frame.
    /// @param input Symmetric Cartesian Hessian [eV/Å²], xyz per atom.
    /// @return Modes and signed frequencies with zero thermochemistry fields.
    cpu::vib::HessianResult run_from_cartesian(const nb::object& frame_obj, const CartesianInput& input)
    {
        auto fref = borrow_molpy_frame(frame_obj);
        auto frame = molecular_frame_(*fref);
        const std::size_t dim = std::size_t{3} * frame.nlocal();
        auto h = copy_cartesian_hessian(input, dim);
        cpu::vib::HessianResult result;
        {
            nb::gil_scoped_release release;
            result = driver_.run_from_cartesian(frame, std::move(h));
        }
        ran_ = true;
        return result;
    }

    [[nodiscard]] cpu::vib::HessianResult last_result() const
    {
        if (!ran_)
        {
            throw std::runtime_error("last_result(): no vibrational analysis has run yet on this "
                                     "Hessian. Run an analysis first.");
        }
        return driver_.last_result();
    }

    /// @brief Refuse a configuration change once the analysis has run.
    ///
    /// `Driver::build()` consumes its pending list, so the plan is compiled
    /// exactly once (on the first `run()`); a setter called afterwards could
    /// not reach it. Failing loud beats silently doing nothing.
    ///
    /// @param setter Name of the setter being refused, for the message.
    /// @throws std::runtime_error once `run()` has completed.
    void require_configurable_(const char* setter) const
    {
        if (built_)
        {
            throw std::runtime_error(std::string(setter) + ": this Hessian has already run and the execution plan is "
                                                           "compiled once, so the change would silently do nothing. "
                                                           "Configure the driver fully before the first run(); a "
                                                           "different configuration means a new Hessian object.");
        }
    }

  private:
    Driver driver_;
    bool requires_charge_ = false;
    bool built_ = false; ///< Has the execution plan been compiled?

    bool ran_ = false; ///< Has either analysis completed successfully?
};

template <class Handle>
void bind_cartesian_modes(nb::class_<Handle>& cls)
{
    cls.def("run_from_cartesian", &Handle::run_from_cartesian, nb::arg("frame"), nb::arg("hessian_ev_ang2").noconvert(),
            "Return a HessianResult from a finite symmetric float64 [3N,3N] "
            "Cartesian matrix in eV/Å² (xyz per atom). Masses come from "
            "atomic_number. No evaluator or force plan is needed. "
            "Energy and entropy fields are zero placeholders. Read cv_tot and cp_tot "
            "for heat capacities at the configured positive temperature.");
}

template <class Bond, class Angle, class Coul, class Handle>
void bind_hessian_forces(nb::class_<Handle>& cls)
{
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::BondHarmonicParams& p) {
            self.require_configurable_("set_evaluator");
            self.driver().set_evaluator(Bond{p.K, p.r0});
        },
        nb::arg("comp"), "Append harmonic bonds from the frame topology.");
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::AngleHarmonicParams& p) {
            self.require_configurable_("set_evaluator");
            self.driver().set_evaluator(Angle{p.K, p.theta0});
        },
        nb::arg("comp"), "Append harmonic angles from the frame topology.");
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::CoulLongParams& p) {
            self.require_configurable_("set_evaluator");
            self.driver().set_evaluator(cpu::task::internal::make_coul_long<Coul>(p));
            self.require_charge();
        },
        nb::arg("comp"), "Append real-space Coulomb forces. Match alpha to KSpaceEwald.");
}

template <class Ewald, class Handle>
void bind_hessian_ewald(nb::class_<Handle>& cls)
{
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::KSpaceEwaldParams& p) {
            self.require_configurable_("set_evaluator");
            self.driver().set_evaluator(Ewald{p.alpha, p.accuracy});
            self.require_charge();
        },
        nb::arg("comp"), "Append reciprocal Ewald forces at fixed cell.");
}
} // namespace ATV::python
