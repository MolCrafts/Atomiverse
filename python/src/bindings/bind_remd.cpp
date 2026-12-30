/// @file python/src/bindings/bind_remd.cpp
#include "bind_modules.h"
#include "molpy_frame_bridge.h"
#include "units_binding.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>
#include <numeric>
#include <type_traits>
#include <utility>

#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/frame/input_snapshot.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/internal/remd_exchange.h"
#include "atomiverse/cpu/path/remd.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/task/internal/potential_builders.h"
#include "atomiverse/cpu/units/frame.h"

using namespace ATV;

namespace
{
struct RemdHandle
{
    const std::vector<double> temperatures;
    const double dt;
    const BigInt steps;
    const std::uint64_t seed;
    const double tau;
    const units::UnitSystem system;
    std::optional<cpu::task::BondHarmonicParams> spring;
    std::optional<cpu::task::PairLJCutParams> pair;
    std::optional<cpu::task::NeighborListParams> neighbor;
    bool running = false;

    struct Trajectory
    {
        cpu::path::Remd driver;
        nb::object owner, prototype;
        cpu::FrameInputSnapshot written;
        std::string source;
        std::optional<units::ReducedReference> reference;

        Trajectory(RemdHandle& h, const nb::object& obj, const cpu::Frame& input)
            : driver(h.temperatures, h.dt, h.steps, h.seed), owner(obj), prototype(obj.attr("copy")()),
              source(units::frame_profile(input)), reference(units::reduced_reference(input))
        {
            driver.set_units(h.system.name());
            driver.set_thermostat_tau(h.tau);
            driver.set_program_builder(
                [](cpu::md::MD& md, double, void* user) {
                    const auto& params = *static_cast<const RemdHandle*>(user);
                    if (params.neighbor)
                        md.set_neighbor(cpu::NeighborList<>{params.neighbor->cutoff, params.neighbor->skin});
                    if (params.pair)
                        md.set_evaluator(cpu::task::internal::make_pair_lj_cut(*params.pair));
                    if (params.spring)
                        md.set_evaluator(cpu::BondHarmonic{params.spring->K, params.spring->r0});
                },
                &h);
        }
    };
    std::unique_ptr<Trajectory> trajectory;

    RemdHandle(std::vector<double> temperatures_, double dt_, BigInt steps_, std::uint64_t seed_, double tau_,
               const std::optional<std::string>& style)
        : temperatures(std::move(temperatures_)), dt(dt_), steps(steps_), seed(seed_), tau(tau_), system([&] {
              cpu::path::internal::validate_ladder(temperatures, dt, steps);
              cpu::path::internal::validate_thermostat_tau(tau);
              return units::from_style(python::resolve_units(style));
          }())
    {
    }

    void require_idle() const
    {
        if (running)
            throw std::runtime_error("Remd is already running");
    }

    template <class Params>
    void replace(std::optional<Params>& term, Params value)
    {
        require_idle();
        // Check each candidate on its own. Coverage and Frame data are checked at run time.
        if constexpr (std::is_same_v<Params, cpu::task::NeighborListParams>)
        {
            cpu::NeighborList<> candidate{value.cutoff, value.skin};
            candidate.apply_default_skin(system.skin);
            (void)candidate.validated_skin();
        }
        else if constexpr (std::is_same_v<Params, cpu::task::PairLJCutParams>)
        {
            if (!std::isfinite(value.s12) || !std::isfinite(value.s13) || !std::isfinite(value.s14))
                throw std::invalid_argument("Remd: LJCut special weights must be finite");
            if (value.typed())
            {
                (void)cpu::task::internal::make_pair_lj_cut(value);
            }
            else if (!std::isfinite(value.epsilon) || value.epsilon < 0 || !std::isfinite(value.sigma) ||
                     value.sigma <= 0 || !std::isfinite(value.cutoff) || value.cutoff <= 0)
            {
                throw std::invalid_argument("Remd: LJCut requires finite epsilon >= 0, sigma > 0 and cutoff > 0");
            }
        }
        else
        {
            (void)cpu::BondHarmonic{value.K, value.r0};
        }
        term = std::move(value);
        trajectory.reset();
    }

    static void validate_bonds(const cpu::Frame& work, const cpu::task::BondHarmonicParams& bonds)
    {
        // BondHarmonic indexes both tables directly by raw type.
        bool found = false;
        if (work.has_bonded())
        {
            const auto& rows = work.meta.get(cpu::kTagIndex);
            const auto partners = work.span(kAtom_bond_atom);
            const auto x = work.span(kAtom_x);
            const auto y = work.span(kAtom_y);
            const auto z = work.span(kAtom_z);
            const auto count = work.span(kAtom_num_bond);
            const auto types = work.span(kAtom_bond_type);
            for (int i = 0; i < work.nlocal(); ++i)
            {
                for (int j = 0; j < count[i]; ++j)
                {
                    const auto t = static_cast<std::size_t>(types(i, j));
                    if (t >= bonds.K.size() || !std::isfinite(bonds.K[t]) || bonds.K[t] <= 0 ||
                        !std::isfinite(bonds.r0[t]) || bonds.r0[t] <= 0)
                    {
                        throw std::invalid_argument("Remd: provide finite positive K and r0 for every "
                                                    "bond type_id");
                    }
                    const int other = rows.at(partners(i, j));
                    double dx = x[i] - x[other];
                    double dy = y[i] - y[other];
                    double dz = z[i] - z[other];
                    work.box.min_image(dx, dy, dz);
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if (!std::isfinite(r2) || r2 == 0)
                    {
                        throw std::invalid_argument("Remd: separate bonded atoms by a finite nonzero "
                                                    "minimum-image distance");
                    }
                    found = true;
                }
            }
        }
        if (!found)
            throw std::invalid_argument("Remd: supply a nonempty Frame bonds block");
    }

    void run(const nb::object& obj, BigInt rounds, std::optional<bool> continue_run)
    {
        require_idle();
        if (!spring && !pair)
            throw std::invalid_argument("Remd: call set_evaluator before run");
        if (rounds < 1)
            throw std::invalid_argument("Remd: n_exchanges must be positive");
        running = true;
        const ATV::detail::ScopeExit finish([this] { running = false; });
        auto frame = borrow_molpy_frame(obj);
        auto input = cpu::from_molpy(*frame);
        const bool resume = continue_run.value_or(trajectory && trajectory->owner.is(obj));
        if (resume && (!trajectory || !trajectory->owner.is(obj) || trajectory->source != units::frame_profile(input) ||
                       trajectory->reference != units::reduced_reference(input) ||
                       trajectory->written.changes(input, cpu::FrameInputSnapshot::state_input) != InputChange::None))
            throw std::invalid_argument("Remd: continue on the same unchanged output Frame with the same settings");
        std::optional<cpu::Frame> converted;
        if (units::frame_profile(input) != system.name())
            converted.emplace(units::convert(input, system.name()));
        auto& work = converted ? *converted : input;
        if (!resume && spring)
        {
            validate_bonds(work, *spring);
        }
        // A failed fresh run preserves the last result. Once propagation starts a
        // failed continuation must discard its partially advanced programs.
        auto next = resume ? std::move(trajectory) : std::make_unique<Trajectory>(*this, obj, input);
        {
            nb::gil_scoped_release release;
            next->driver.run(work, rounds);
        }
        if (converted)
        {
            auto output = units::convert(std::move(*converted), next->source, next->reference);
            // Keep the caller's box, masses and untouched columns bit-exact.
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                std::copy_n(output.span(key).data(), input.nlocal(), input.span(key).data());
            input.meta.copy_serializable_from(output.meta);
        }
        cpu::to_molpy(input, *frame, false);
        next->written.capture(input, cpu::FrameInputSnapshot::state_input);
        trajectory = std::move(next);
    }

    [[nodiscard]] nb::object replica(int index) const
    {
        require_idle();
        if (!trajectory)
            throw std::out_of_range("Remd: run successfully before reading a slot");
        auto slot = trajectory->driver.replica(index);
        auto copy = trajectory->prototype.attr("copy")();
        cpu::to_molpy(slot, *borrow_molpy_frame(copy));
        return copy;
    }
};
} // namespace

void bind_remd(nb::module_& m)
{
    nb::class_<RemdHandle>(m, "Remd",
                           "Temperature replica exchange with independent "
                           "velocity Verlet and CSVR programs.")
        .def(nb::init<std::vector<double>, double, BigInt, std::uint64_t, double, const std::optional<std::string>&>(),
             nb::arg("temperatures"), nb::arg("dt"), nb::arg("steps_per_exchange") = 10, nb::arg("seed") = 1,
             nb::arg("thermostat_tau") = 100., nb::arg("units") = nb::none(),
             "Supply at least two increasing positive temperatures. dt and "
             "thermostat_tau use style time (ps in metal). A fresh run restarts "
             "the seed.")
        .def(
            "set_evaluator",
            [](RemdHandle& self, const cpu::task::BondHarmonicParams& p) { self.replace(self.spring, p); },
            nb::arg("evaluator"), "Copy or replace harmonic tables indexed by raw bond type_id. Combines with LJCut.")
        .def(
            "set_evaluator", [](RemdHandle& self, const cpu::task::PairLJCutParams& p) { self.replace(self.pair, p); },
            nb::arg("evaluator"),
            "Copy or replace LJCut settings. Use nonnegative epsilon and positive sigma and "
            "cutoff. All parameters, including special weights, must be finite.")
        .def(
            "set_neighbor",
            [](RemdHandle& self, const cpu::task::NeighborListParams& p) { self.replace(self.neighbor, p); },
            nb::arg("neighbor"),
            "Copy a finite nonnegative cutoff and optional skin for each slot. "
            "The run checks that the list covers every pair cutoff.")
        .def("run", &RemdHandle::run, nb::arg("frame"), nb::arg("n_exchanges"), nb::kw_only(),
             nb::arg("continue_run") = nb::none(),
             "Write back cold coordinates and metadata, preserving velocities, forces and box. "
             "The same unchanged Frame continues the schedule and streams. A different Frame starts fresh. "
             "Set continue_run to True to require continuation or False to restart. A successful setter resets the "
             "trajectory. A rejected setter preserves the "
             "trajectory.")
        .def("replica", &RemdHandle::replica, nb::arg("index"),
             "Return a detached Frame for a zero-based temperature slot in input order and units, with velocities and "
             "forces.")
        .def_prop_ro(
            "assignment",
            [](const RemdHandle& h) {
                h.require_idle();
                if (h.trajectory)
                    return h.trajectory->driver.assignment();
                std::vector<int> identity(h.temperatures.size());
                std::iota(identity.begin(), identity.end(), 0);
                return identity;
            },
            "Original walker at each temperature slot, initially the identity.")
        .def_prop_ro(
            "exchange_attempts",
            [](const RemdHandle& h) {
                h.require_idle();
                return h.trajectory ? h.trajectory->driver.exchange_attempts() : 0;
            },
            "Cumulative attempts in this trajectory.")
        .def_prop_ro(
            "exchange_accepts",
            [](const RemdHandle& h) {
                h.require_idle();
                return h.trajectory ? h.trajectory->driver.exchange_accepts() : 0;
            },
            "Cumulative accepts in this trajectory.");
}
