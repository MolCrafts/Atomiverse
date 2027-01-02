/// @file python/src/bindings/bind_md.cpp
/// @brief MD driver + component bindings aligned with the C++ categorical API.
///
/// Public surface mirrors ``examples/cpp/08_md_lj.cpp`` and ``cpu::md::MD``:
///
/// @code
///   sim.set_evaluator(PairLJCut{…});
///   sim.set_neighbor(NeighborList{…});
///   sim.set_integrator(VelocityVerlet{…});
///   sim.set_thermostat(NoseHoover{…});
///   sim.set_observer(InitVelocity{…});
///   sim.set_thermo(N);
///   sim.build(); sim.run(frame, n_steps);
/// @endcode
///
/// Component classes are bound as ``cpu::task::*Params`` mirrors, the payload of the MPI
/// launcher's TaskSpec. ``MdHandle`` materializes the C++ component on each setter and records the
/// mirror entry.

#include "atomiverse/cpu/electrodes/charge_aspc.h"
#include "atomiverse/cpu/electrodes/charging_work.h"
#include "bind_modules.h"
#include "capture_stats.h"
#include "deform_setter.h"
#include "electrode_history.h"
#include "evaluator_setters.h"
#ifdef ATV_HAS_KSPACE
#include "lj_pme_params.h"
#endif
#include "frame_guards.h"
#include "molpy_frame_bridge.h"
#include "potential_headers.h"
#ifdef ATV_HAS_PATH
#include "atomiverse/cpu/bias/abf.h"
#endif
#include "radial_setters.h"
#include "respa_schedule.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "atomiverse/core/profile.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/unit_system.h"
#include "atomiverse/cpu/dynamics/barostat.h"
#include "atomiverse/cpu/dynamics/berendsen.h"
#include "atomiverse/cpu/dynamics/brownian.h"
#include "atomiverse/cpu/dynamics/configurational_temperature.h"
#include "atomiverse/cpu/dynamics/const_pot_bo.h"
#include "atomiverse/cpu/dynamics/deform.h"
#include "atomiverse/cpu/dynamics/deform_wiggle.h"
#include "atomiverse/cpu/dynamics/dipole_electrode_joint.h"
#include "atomiverse/cpu/dynamics/fix_addforce.h"
#include "atomiverse/cpu/dynamics/fix_aveforce.h"
#include "atomiverse/cpu/dynamics/fix_csvr.h"
#include "atomiverse/cpu/dynamics/fix_dfield.h"
#include "atomiverse/cpu/dynamics/fix_efield.h"
#include "atomiverse/cpu/dynamics/fix_force_projection.h"
#include "atomiverse/cpu/dynamics/fix_gravity.h"
#include "atomiverse/cpu/dynamics/fix_langevin.h"
#include "atomiverse/cpu/dynamics/fix_lincs.h"
#include "atomiverse/cpu/dynamics/fix_move.h"
#include "atomiverse/cpu/dynamics/fix_oscillating_efield.h"
#include "atomiverse/cpu/dynamics/fix_rattle.h"
#include "atomiverse/cpu/dynamics/fix_recenter.h"
#include "atomiverse/cpu/dynamics/fix_setforce.h"
#include "atomiverse/cpu/dynamics/fix_settle.h"
#include "atomiverse/cpu/dynamics/fix_shake.h"
#include "atomiverse/cpu/dynamics/fix_smd_cvel.h"
#include "atomiverse/cpu/dynamics/fix_spring_couple.h"
#include "atomiverse/cpu/dynamics/fix_spring_self.h"
#include "atomiverse/cpu/dynamics/fix_spring_tether.h"
#include "atomiverse/cpu/dynamics/fix_viscous.h"
#include "atomiverse/cpu/dynamics/fix_wall_harmonic.h"
#include "atomiverse/cpu/dynamics/fix_wall_lj.h"
#include "atomiverse/cpu/dynamics/fix_wall_lj1043.h"
#include "atomiverse/cpu/dynamics/fix_wall_morse.h"
#include "atomiverse/cpu/dynamics/fix_wall_reflect.h"
#include "atomiverse/cpu/dynamics/fix_wall_region.h"
#include "atomiverse/cpu/dynamics/gear_pc.h"
#include "atomiverse/cpu/dynamics/init.h"
#include "atomiverse/cpu/dynamics/internal/masses.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/nose_hoover.h"
#include "atomiverse/cpu/dynamics/nose_hoover_nh.h"
#include "atomiverse/cpu/dynamics/nve_limit.h"
#include "atomiverse/cpu/dynamics/nvt_sllod.h"
#include "atomiverse/cpu/dynamics/parrinello_rahman_npt.h"
#include "atomiverse/cpu/dynamics/qeq.h"
#include "atomiverse/cpu/dynamics/rigid_nvt.h"
#include "atomiverse/cpu/dynamics/temp_rescale.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/input_snapshot.h"
#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "virtual_sites.h"
#include "voronoi_volume.h"
#ifdef ATV_HAS_FEM
#include "atomiverse/cpu/multiscale/continuum_contact.h"
#include "atomiverse/cpu/multiscale/continuum_tie.h"
#include "atomiverse/cpu/multiscale/elastic_solid.h"
#include "atomiverse/cpu/multiscale/molpy_exchange.h"
#endif
#include "atomiverse/cpu/observe/capacitance_charge_fluctuation.h"
#include "atomiverse/cpu/observe/charge_autocorr.h"
#include "atomiverse/cpu/observe/classical_polarization.h"
#include "atomiverse/cpu/observe/elastance_observer.h"
#include "atomiverse/cpu/observe/electrode_charge.h"
#ifdef ATV_HAS_ANALYSIS
#include "atomiverse/cpu/observe/msd.h"
#include "atomiverse/cpu/observe/rdf.h"
#include "atomiverse/cpu/observe/vacf.h"
#endif
#include "atomiverse/cpu/observe/potential_profile.h"
#include "atomiverse/cpu/observe/species_density_profile.h"
#include "atomiverse/cpu/observe/voronoi_volume.h"
#include "atomiverse/cpu/units/frame.h"
#include "charging_work.h"
#include "dfield.h"
#include "qeq.h"
#include "units_binding.h"
// `evaluator_setters.h` registers the force sources; `potential_headers.h` is for the
// `PhaseBuilder` at the bottom of this file, which constructs some of them directly.
#include "atomiverse/cpu/record/pressure_series_recorder.h"
#include "atomiverse/cpu/record/thermo.h"
#ifdef ATV_HAS_IO
#include "atomiverse/cpu/record/xyz_recorder.h"
#endif
#ifdef ATV_HAS_IO
#include "atomiverse/cpu/record/mrec_recorder.h"
#endif
#include "atomiverse/cpu/task/launcher_gate.h"
#include "atomiverse/cpu/task/task_spec.h"

#ifdef ATV_HAS_MPI
#include <mpi.h>

#include "atomiverse/cpu/task/task_protocol.h"
#endif

namespace ATV::python
{
struct ConstPotBinding
{
    // A new list refers to the rows entering this run. Keep its index across
    // later chunks, even if write-back or a spatial sort changes row order.
    static void bind_volumes(cpu::md::ConstPotBO& bo, const cpu::Frame& input, bool continued)
    {
        if (!bo.site_volume_.empty() && (!continued || bo.volume_rows_.empty()))
            bo.volume_rows_ = input.meta.get(cpu::kTagIndex);
    }
};
} // namespace ATV::python

using namespace ATV;
using cpu::task::MDBinding;
using cpu::task::MDComponentEntry;
using cpu::task::ramp_end;
using cpu::task::ramp_end_wire;

namespace
{

constexpr std::array<std::pair<const char*, ATV::md::ElectrodeNeutrality>, 3> kNeutralityNames{
    {{"none", ATV::md::ElectrodeNeutrality::None},
     {"electrodes", ATV::md::ElectrodeNeutrality::Electrodes},
     {"system", ATV::md::ElectrodeNeutrality::System}}};

using ElectrodeSolver = cpu::md::ConstPotBO::Solver;
constexpr std::array<std::pair<const char*, ElectrodeSolver>, 2> kElectrodeSolverNames{
    {{"cholesky", ElectrodeSolver::Cholesky}, {"cg", ElectrodeSolver::ConjugateGradient}}};

void set_electrode_solver(cpu::md::ConstPotBO& bo, const std::string& solver)
{
    for (const auto& [name, value] : kElectrodeSolverNames)
    {
        if (solver == name)
        {
            bo.set_solver(value);
            return;
        }
    }
    throw std::invalid_argument("ConstPotBO: solver must be 'cholesky' or 'cg'");
}

const char* electrode_solver_name(const cpu::md::ConstPotBO& bo)
{
    for (const auto& [name, value] : kElectrodeSolverNames)
    {
        if (bo.solver() == value)
            return name;
    }
    throw std::logic_error("ConstPotBO: unnamed solver");
}

std::optional<std::vector<double>> predict_charges(const cpu::electrodes::ChargeASPC& history)
{
    std::vector<double> charges;
    if (!history.predict(charges))
    {
        return std::nullopt;
    }
    return charges;
}

/// The profile lives on this process's driver; under the MPI launcher each
/// run() is a task on fresh rank drivers, which this handle cannot read.
void require_local_profile()
{
    if (cpu::task::LauncherGate{}.active())
    {
        throw std::runtime_error("MD profiling reads this process's driver; under the MPI "
                                 "launcher run() executes as a task on the ranks. Profile "
                                 "without the launcher (or from C++ on each rank).");
    }
}

/// Bound MD driver + TaskSpec mirror of its registrations.
class MdHandle
{
  public:
    MdHandle() = default;
    MdHandle(const MdHandle&) = delete;
    MdHandle& operator=(const MdHandle&) = delete;
    MdHandle(MdHandle&&) = delete;
    MdHandle& operator=(MdHandle&&) = delete;

    [[nodiscard]] cpu::md::MD& driver() { return driver_; }
    [[nodiscard]] const cpu::md::MD& driver() const { return driver_; }

    /// @brief Borrow the electrode work term, whose charges `run()` then requires.
    void set_charging_work(cpu::electrodes::ChargingWork& work)
    {
        set_local_evaluator(work, "ChargingWork", true);
        charging_work_ = true;
    }

    // Declared before the driver, which borrows the mounted terms.
    // NOLINTNEXTLINE(misc-non-private-member-variables-in-classes): the setters shared by all handles reach it
    python::SoftTerms soft_terms;

  private:
    // Ramping components the handle owns so `run()` can hand them their run
    // span, exactly as the launcher path gets it from the task materializer.
    // Declared BEFORE `driver_`: members are destroyed in reverse declaration
    // order, so a borrowed component outlives the driver that references it.
    std::unique_ptr<cpu::md::NoseHooverNH> npt_owned_;
    std::unique_ptr<cpu::md::Berendsen> berendsen_;
    std::vector<std::unique_ptr<cpu::md::TempRescale>> rescale_owned_;
    std::vector<std::unique_ptr<cpu::md::FixLangevin>> langevin_owned_;
#ifdef ATV_HAS_IO
    // Borrowed by the driver so `run()` can commit them: after a run returns
    // the store holds every frame so far, although the run stays live.
    std::vector<std::unique_ptr<cpu::MrecRecorder>> mrec_owned_;
#endif
    // The trajectory: the molpy.Frame it runs on and the engine frame that
    // carries it across `run()` calls (engine row order). Declared before
    // the driver, which keeps the engine frame's address.
    nb::object frame_owner_;
    std::unique_ptr<cpu::Frame> work_;
    std::vector<TagInt> import_tags_;      ///< molpy row order, by tag
    cpu::FrameInputSnapshot written_back_; ///< the molpy.Frame as run() left it
    bool writeback_pending_ = false;       ///< engine state may differ after a failed continuation
#ifdef ATV_HAS_FEM
    bool has_solid_ = false;                ///< the frame carries a solid too
    cpu::FrameInputSnapshot solid_written_; ///< that solid as run() left it
#endif

    std::optional<cpu::md::VirtualSites> sites_;
    bool charging_work_ = false;
    bool streaming_ = false;
    bool ended_ = false;
    cpu::md::MD driver_;
    std::vector<MDComponentEntry> mirror_;

    static void require_conservative_dpd(const cpu::task::PairDpdParams& dpd)
    {
        if (dpd.gamma > 0)
        {
            throw std::invalid_argument("Berendsen cannot share a driver with a DPD thermostat. "
                                        "Set gamma = 0 for conservative DPD forces.");
        }
    }

  public:
    /// @brief Refuse a configuration change once the driver has run.
    ///
    /// The execution plan is compiled exactly once (`Driver::build()` consumes
    /// its pending list, so a re-build is not a repeatable operation), which
    /// means a setter called after the first `run()` cannot reach the compiled
    /// plan. Left unchecked it is either silently dropped or detonates the
    /// next `run()` with a component-validation error naming the wrong
    /// culprit, so it fails loud here instead. The same refusal applies on the
    /// MPI launcher path, where the mirror IS re-sent per run: one script must
    /// mean one configuration whether or not it runs under the launcher.
    ///
    /// @param setter Name of the setter being refused, for the message.
    /// @throws std::runtime_error once `run()` has completed.
    void require_configurable_(const char* setter) const
    {
        if (ran_ || ended_)
        {
            throw std::runtime_error(std::string(setter) + ": MD has already run; construct a new MD to change the "
                                                           "configuration.");
        }
    }

    // Borrow a live component/node; keep_alive keeps its Python owner alive.
    template <typename Evaluator>
    void set_local_evaluator(Evaluator& evaluator, const char* name, bool coulomb = false)
    {
        require_configurable_("set_evaluator");
        driver_.set_evaluator_ref(evaluator);
        unmirrored_coulomb_ |= coulomb;
#ifdef ATV_HAS_KSPACE
        if constexpr (std::is_same_v<Evaluator, cpu::KSpacePPPM>)
            open_axes_[2] |= evaluator.slab_factor().has_value();
#endif
        water_tags_ |= std::is_same_v<Evaluator, cpu::PairE3B>;
        requires_mass_ |= std::is_same_v<Evaluator, cpu::md::FixGravity>;
        unmirrored_.emplace_back(name);
    }

    /// @brief Register a force source the task wire cannot carry.
    ///
    /// A local-only electrostatic evaluator still requires a charge column
    /// even though its parameters are absent from the launcher task.
    template <typename Component>
    void set_unmirrored_evaluator(Component comp, const char* name, bool coulomb)
    {
        require_configurable_("set_evaluator");
        if (coulomb)
            unmirrored_coulomb_ = true;
        unmirrored_.emplace_back(name);
        driver_.set_evaluator(std::move(comp));
    }

    double barostat_reference_temperature() const
    {
        if (!work_ || !npt_owned_ || !npt_owned_->barostat())
            throw std::runtime_error("Run MD with a local NoseHooverNH barostat first (zero steps suffice)");
        return npt_owned_->reference_temperature();
    }

    /// @brief Install a local selector outside the MPI task payload.
    void set_adaptive_timestep(double xmax, int every, std::optional<double> tmin, std::optional<double> tmax,
                               std::optional<double> emax, std::optional<int> group_mask)
    {
        require_configurable_("set_adaptive_timestep");
        driver_.set_adaptive_timestep(xmax, every, tmin, tmax, emax, group_mask);
        unmirrored_.emplace_back("adaptive timestep");
    }

    /// @brief Multiple-timestep rRESPA; single rank, so not mirrored into
    ///        the MPI task payload.
    void set_respa_(std::vector<int> loop, const std::map<std::string, int>& levels)
    {
        require_configurable_("set_respa");
        driver_.set_respa(ATV::python::respa_schedule(std::move(loop), levels));
        unmirrored_.emplace_back("respa");
    }

    void set_pressure_series(std::string path, int every, double epsilon_ev, int direction)
    {
        require_configurable_("set_pressure_series");
        driver_.set_record(cpu::md::PressureSeries{std::move(path), every, epsilon_ev, direction});
        unmirrored_.emplace_back("pressure_series");
    }

    void set_thermo(int every, std::vector<std::string> keywords)
    {
        if (keywords.empty())
        {
            set_categorical("set_thermo", cpu::task::ThermoParams{every}, cpu::Thermo{every});
            return;
        }
        require_configurable_("set_thermo");
        driver_.set_thermo(every, std::move(keywords));
        unmirrored_.emplace_back("custom thermo");
    }

    void set_deform(const std::string& mode, double rate, double dt, int axis)
    {
        require_configurable_("set_deform");
        ATV::python::register_deform<cpu::md::Deform>(driver_, mode, rate, dt, axis);
        unmirrored_.emplace_back("deform");
    }

    void set_berendsen(const cpu::md::Berendsen& bath)
    {
        require_configurable_("set_thermostat");
        if (berendsen_)
            throw std::invalid_argument("Berendsen already installed");
        for (const auto& entry : mirror_)
        {
            if (const auto* dpd = std::get_if<cpu::task::PairDpdParams>(&entry.params))
                require_conservative_dpd(*dpd);
        }
        auto owned = std::make_unique<cpu::md::Berendsen>(bath);
        driver_.set_thermostat_ref(*owned);
        berendsen_ = std::move(owned);
        unmirrored_.emplace_back("Berendsen");
    }

    void set_deform_wiggle(int axis, double amplitude, double period, bool velocity, BigInt elapsed_steps)
    {
        require_configurable_("set_deform");
        using Drive = cpu::md::DeformWiggle;
        const auto remap = velocity ? Drive::Remap::velocity : Drive::Remap::position;
        driver_.set_observer(Drive{axis, amplitude, period, remap, elapsed_steps});
        unmirrored_.emplace_back("deform wiggle");
    }

    void set_temp_rescale(const cpu::md::TempRescale& bath)
    {
        require_configurable_("set_thermostat");
        rescale_owned_.push_back(std::make_unique<cpu::md::TempRescale>(bath));
        driver_.set_thermostat_ref(*rescale_owned_.back());
        unmirrored_.emplace_back("TempRescale");
    }

    void set_nvt_sllod_(cpu::md::NvtSllod integrator)
    {
        require_configurable_("set_integrator");
        unmirrored_.emplace_back("nvt_sllod");
        driver_.set_integrator(std::move(integrator));
    }

    template <typename Wall>
    void set_wall(Wall& wall)
    {
        require_configurable_("set_evaluator");
        requires_velocity_ |= std::is_same_v<Wall, cpu::md::FixViscous>;
        if constexpr (std::is_same_v<Wall, cpu::md::FixSpringSelf> || std::is_same_v<Wall, cpu::md::FixSmdCvel> ||
                      std::is_same_v<Wall, cpu::md::FixSpringCouple> || std::is_same_v<Wall, cpu::md::FixSpringTether>)
        {
            attach_exclusive_(wall, wall.name());
        }
        driver_.on(ATV::md::Phase::post_force).add_ref(wall, wall.default_bindings().front().order);
        if constexpr (ConfiningWalls::contains<Wall>)
            open_axes_[wall.axis()] = true;
        unmirrored_.push_back(wall.name());
    }

    /// @brief Borrow an integrator that has no MPI task representation.
    template <typename Integrator>
    void set_local_integrator_(Integrator& integrator)
    {
        require_configurable_("set_integrator");
        if constexpr (std::is_same_v<Integrator, cpu::md::RigidNVT>)
        {
            if (rigid_ == &integrator)
                return;
            if (attached_rigid_.contains(&integrator))
                throw std::invalid_argument("RigidNVT already attached to another MD driver");
        }
        driver_.set_integrator_ref(integrator);
        if constexpr (std::is_same_v<Integrator, cpu::md::RigidNVT>)
        {
            attached_rigid_.insert(&integrator);
            attached_rigid_.erase(rigid_);
            rigid_ = &integrator;
        }
        unmirrored_.push_back(integrator.name());
    }

    void set_settle(const cpu::md::FixSettle& fix)
    {
        require_configurable_("set_observer");
        unmirrored_.push_back(fix.name());
        driver_.set_observer(cpu::md::FixSettle(fix));
    }

    void set_sites(const cpu::md::VirtualSites& table)
    {
        require_configurable_("set_observer");
        if (sites_)
            throw nb::value_error("Register all virtual sites in one table");
        auto& snapshot = sites_.emplace(table);
        unmirrored_.emplace_back("VirtualSites");
        driver_.set_observer(cpu::md::VirtualSites::Place{snapshot});
        driver_.set_observer(cpu::md::VirtualSites::Redistribute{snapshot});
    }

    ~MdHandle()
    {
        for (const auto* component : exclusive_components_)
            attached_components_.erase(component);
        if (rigid_)
            attached_rigid_.erase(rigid_);
        if (electrode_solver_)
            attached_solvers_.erase(electrode_solver_);
    }

    // The force evaluator takes a copy of the field when registered.
    static void set_electrode_field(cpu::md::ConstPotBO& solver, double Ex, double Ey, double Ez)
    {
        if (attached_solvers_.contains(&solver))
        {
            throw std::invalid_argument("ConstPotBO: call set_field before MD.set_observer and use a new MD "
                                        "driver for a different field");
        }
        solver.set_field(Ex, Ey, Ez);
    }

    /// @brief Borrow a local observer and its live diagnostics.
    template <typename Observer>
    void set_local_observer_(Observer& observer)
    {
        require_configurable_("set_observer");
        constexpr bool solver_observer =
            std::is_same_v<Observer, cpu::ChargeChargeAutocorr> || std::is_same_v<Observer, cpu::ElastanceObserver>;
        if constexpr (std::is_same_v<Observer, cpu::md::QEq> || std::is_same_v<Observer, cpu::md::ConstPotBO> ||
                      std::is_same_v<Observer, cpu::md::DipoleElectrodeJoint>)
        {
            if (electrode_solver_)
                throw std::invalid_argument("MD already has a charge solver (QEq, ConstPotBO or joint charge solver)");
            if (!attached_solvers_.insert(&observer).second)
                throw std::invalid_argument("charge solver already attached to another MD driver");
            electrode_solver_ = &observer;
            if constexpr (std::is_same_v<Observer, cpu::md::DipoleElectrodeJoint>)
                charge_reader_ = "DipoleElectrodeJoint";
            if constexpr (std::is_same_v<Observer, cpu::md::QEq>)
                charge_reader_ = "QEq";
            unmirrored_coulomb_ = true;
        }
        else if constexpr (std::is_same_v<Observer, cpu::ElectrodeChargeObserver>)
        {
            charges_.attach(observer);
            charge_reader_ = "ElectrodeChargeObserver";
        }
        else if constexpr (solver_observer || std::is_same_v<Observer, cpu::CapacitanceChargeFluctuation> ||
                           std::is_same_v<Observer, cpu::SpeciesDensityProfile>)
        {
            if constexpr (std::is_same_v<Observer, cpu::CapacitanceChargeFluctuation>)
                charge_reader_ = "CapacitanceChargeFluctuation";
            if constexpr (solver_observer)
            {
                if (observer.solver() != electrode_solver_)
                {
                    throw std::invalid_argument("register the same ConstPotBO "
                                                "with MD.set_observer first");
                }
            }
            if (!electrode_observers_.insert(&observer).second)
            {
                throw std::invalid_argument("electrode observer already "
                                            "registered with this MD driver");
            }
        }
#ifdef ATV_HAS_ANALYSIS
        else if constexpr (std::is_base_of_v<cpu::md::AsyncObserver, Observer>)
        {
            if (observer.frequency() < 0)
                throw std::invalid_argument("Trajectory observer freq must be nonnegative");
            if (!attached_components_.contains(&observer))
            {
                if constexpr (std::is_same_v<Observer, RDF>)
                {
                    if (observer.n_samples())
                        throw std::invalid_argument("Use a new RDF for a new trajectory");
                }
                else if (observer.n_frames())
                {
                    throw std::invalid_argument("Use a new correlator for a new trajectory");
                }
            }
            attach_exclusive_(observer, observer.name());
            streaming_ = true;
        }
#endif
        else if constexpr (std::is_same_v<Observer, cpu::md::FixMove>)
        {
            attach_exclusive_(observer, "FixMove");
        }
#ifdef ATV_HAS_FEM
        else if constexpr (std::is_same_v<Observer, cpu::ElasticSolid>)
        {
            if (observer.coupling() == cpu::SolidCoupling::MassProjection)
                attach_exclusive_(observer, "MassProjection");
        }
#endif
        unmirrored_.push_back(observer.name());
        driver_.set_observer_ref(observer);
        if constexpr (std::is_same_v<Observer, cpu::md::FixWallReflect>)
            reflecting_[observer.axis()] = true;
        if constexpr (std::is_same_v<Observer, cpu::PotentialProfile> ||
                      std::is_same_v<Observer, cpu::md::ClassicalPolarization>)
            unmirrored_coulomb_ = true;
    }

#ifdef ATV_HAS_FEM
    /// @brief Borrow a component that couples the atoms to a solid.
    template <typename Coupling>
    void set_solid_(Coupling& coupling)
    {
        set_local_observer_(coupling);
        has_solid_ = true;
    }

    /// The solid of a molpy.Frame, which is not converted between units.
    cpu::Frame read_solid_(const molrs::FrameRef& frame) const
    {
        const auto style = molrs::frame_get_meta(frame, "units_style");
        if (std::string(style.string_value) != driver_.units().name())
        {
            throw std::invalid_argument("MD.run: a solid is not converted between units; give the "
                                        "frame in the units of the run, " +
                                        std::string(driver_.units().name()));
        }
        return cpu::solid_from_molpy(frame);
    }

    void check_solid_edit_(const cpu::Frame& solid)
    {
        // A projected trajectory owns a fixed map. Reject an edit
        // before tearing down the live clock and its initializers.
        if (std::ranges::any_of(driver_.plan().components(), [](const auto* c) {
                const auto* body = dynamic_cast<const cpu::ElasticSolid*>(c);
                return body && body->coupling() == cpu::SolidCoupling::MassProjection;
            }))
        {
            for (const auto& axis : cpu::fem::Elasticity::kUnknowns)
            {
                if (!solid.has("nodes", axis.value.key))
                    continue;
                const auto u = solid.span(axis.value);
                for (int i = 0; i < solid.block("nodes").rows(); ++i)
                {
                    if (!std::isfinite(u[i]))
                    {
                        throw std::invalid_argument(std::string("ElasticSolid: nonfinite nodes.") + axis.value.key);
                    }
                }
            }
            throw std::invalid_argument("MassProjection: use a fresh Frame to change the mesh, ties or displacements");
        }
    }

    /// Columns whose edit means another solid. Loads, holds and velocities may
    /// change between two calls of the same trajectory.
    static bool solid_shape_(std::string_view block, const cpu::ColumnRef& column)
    {
        return block != "nodes" || column.key.size() == 1 || (column.key.size() == 2 && column.key[0] == 'u');
    }
#endif

    /// The atoms of a molpy.Frame, in the units of the run.
    cpu::Frame read_atoms_(const molrs::FrameRef& frame, nb::handle obj) const
    {
        std::span<const std::string_view> elsewhere;
#ifdef ATV_HAS_FEM
        if (has_solid_)
            elsewhere = cpu::kSolidBlocks;
#endif
        // Borrow only for this import. Writeback can replace the arrays before
        // the continuation snapshot, so it must acquire its own views.
        constexpr std::array keys{"x", "y", "z", "vx", "vy", "vz", "fx", "fy", "fz", "mass", "charge"};
        using Column = nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
        std::array<Column, keys.size()> columns;
        cpu::internal::AtomViews views;
        views.open_axes = open_axes_;
        views.open_axes[2] |= std::ranges::any_of(driver_.plan().components(), is_slab_ewald);
        if (molrs::frame_has_block(frame, "atoms") && obj.type().is(nb::module_::import_("molpy").attr("Frame")))
        {
            nb::object atoms = obj["atoms"];
            for (std::size_t i = 0; i < keys.size(); ++i)
            {
                const auto* key = keys[i];
                if (nb::cast<bool>(atoms.attr("__contains__")(key)) && nb::try_cast(atoms[key], columns[i], false))
                    views.real.emplace(key, std::span(columns[i].data(), columns[i].size()));
            }
        }
        return cpu::internal::materialize(frame, cpu::internal::EmptyHost::reject, {}, driver_.units().name(),
                                          elsewhere, cpu::internal::FixedAtoms::reject,
                                          cpu::internal::SpecialList::build, false, views, {}, reflecting_);
    }

    template <typename Params, typename Component>
    void set_categorical(const char* setter, const Params& p, Component&& comp)
    {
        require_configurable_(setter);
        using P = std::decay_t<Params>;
        if constexpr (std::is_same_v<P, cpu::task::PairDpdParams>)
        {
            if (berendsen_)
                require_conservative_dpd(p);
        }
        if constexpr (std::is_same_v<P, cpu::task::PairLJCutParams> ||
                      std::is_same_v<P, cpu::task::BondHarmonicParams> ||
                      std::is_same_v<P, cpu::task::AngleHarmonicParams> ||
                      std::is_same_v<P, cpu::task::PairCoulCutParams> || std::is_same_v<P, cpu::task::CoulLongParams> ||
                      std::is_same_v<P, cpu::task::PairLJCutCoulLongParams> ||
                      std::is_same_v<P, cpu::task::DihedralMultiHarmonicParams>
                      // The widened real-space catalogue: six pair styles and
                      // three bonded ones, all on the same plural evaluator
                      // slot — they JOIN the styles above, never replace them.
                      || std::is_same_v<P, cpu::task::PairMorseParams> ||
                      std::is_same_v<P, cpu::task::PairBuckParams> || std::is_same_v<P, cpu::task::PairBornParams> ||
                      std::is_same_v<P, cpu::task::PairYukawaParams> || std::is_same_v<P, cpu::task::PairWcaParams> ||
                      std::is_same_v<P, cpu::task::PairDpdParams> || std::is_same_v<P, cpu::task::BondFeneParams> ||
                      std::is_same_v<P, cpu::task::DihedralCharmmParams> ||
                      std::is_same_v<P, cpu::task::ImproperHarmonicParams> ||
                      std::is_same_v<P, cpu::task::AngleCosineParams>
                      // A uniform field is a force source on the same slot
                      // (force phase), as cpu::md::FixEfield documents.
                      || std::is_same_v<P, cpu::task::FixEfieldParams>)
        {
            driver_.set_evaluator(std::forward<Component>(comp));
#ifdef ATV_HAS_KSPACE
        }
        else if constexpr (std::is_same_v<P, cpu::task::KSpacePmeParams> ||
                           std::is_same_v<P, cpu::task::KSpacePppmParams>)
        {
            // Move-only (it owns FFT plans), so the component arrives here
            // already moved from the setter's prvalue.
            driver_.set_evaluator(std::forward<Component>(comp));
#endif
#ifdef ATV_HAS_SEMIEMPIRICAL
        }
        else if constexpr (std::is_same_v<P, cpu::task::AM1Params>)
        {
            // A semiempirical force source rides the same plural evaluator
            // slot as the pair styles — that is what makes an MD run BOMD.
            driver_.set_evaluator(std::forward<Component>(comp));
#endif
#ifdef ATV_HAS_PW
        }
        else if constexpr (std::is_same_v<P, cpu::task::PWParams>)
        {
            // Plane-wave DFT is the other force source that makes the loop
            // Born-Oppenheimer; move-only (it owns FFT plans), so the
            // component arrives here already moved from the setter.
            driver_.set_evaluator(std::forward<Component>(comp));
#endif
        }
        else if constexpr (std::is_same_v<P, cpu::task::NeighborListParams>)
        {
            driver_.set_neighbor(std::forward<Component>(comp));
        }
        else if constexpr (std::is_same_v<P, cpu::task::BrownianParams>)
        {
            driver_.set_integrator_ref(comp);
        }
        else if constexpr (std::is_same_v<P, cpu::task::VelocityVerletParams> ||
                           std::is_same_v<P, cpu::task::ParrinelloRahmanNptParams>)
        {
            // Neither carries a temperature ramp — no span to install.
            driver_.set_integrator(std::forward<Component>(comp));
        }
        else if constexpr (std::is_same_v<P, cpu::task::NoseHooverNhParams>)
        {
            // Keep the old instance alive until the driver has registered the
            // replacement's mode-dependent phase order at a distinct address.
            auto owned = std::make_unique<cpu::md::NoseHooverNH>(std::forward<Component>(comp));
            driver_.set_integrator_ref(*owned);
            npt_owned_ = std::move(owned);
        }
        else if constexpr (std::is_same_v<P, cpu::task::NoseHooverParams> ||
                           std::is_same_v<P, cpu::task::FixCsvrParams>)
        {
            driver_.set_thermostat(std::forward<Component>(comp));
        }
        else if constexpr (std::is_same_v<P, cpu::task::FixLangevinParams>)
        {
            // Same ramp ownership as NPT; the thermostat slot is plural, so
            // the unique_ptr vector keeps every element's address stable.
            langevin_owned_.push_back(std::make_unique<cpu::md::FixLangevin>(std::forward<Component>(comp)));
            driver_.set_thermostat_ref(*langevin_owned_.back());
        }
        else if constexpr (std::is_same_v<P, cpu::task::BerendsenBarostatParams>)
        {
            driver_.set_barostat(std::forward<Component>(comp));
        }
        else if constexpr (std::is_same_v<P, cpu::task::InitVelocityParams> ||
                           std::is_same_v<P, cpu::task::FixShakeParams> ||
                           std::is_same_v<P, cpu::task::FixRattleParams> ||
                           std::is_same_v<P, cpu::task::FixLincsParams> ||
                           std::is_same_v<P, cpu::task::ZeroMomentumParams>)
        {
            driver_.set_observer(std::forward<Component>(comp));
        }
        else if constexpr (std::is_same_v<P, cpu::task::ThermoParams>)
        {
            driver_.set_thermo(static_cast<const cpu::task::ThermoParams&>(p).freq);
        }
#ifdef ATV_HAS_IO
        else if constexpr (std::is_same_v<P, cpu::task::MrecRecorderParams>)
        {
            // Borrowed: `run()` commits it before returning.
            mrec_owned_.push_back(std::make_unique<cpu::MrecRecorder>(std::forward<Component>(comp)));
            driver_.set_record_ref(*mrec_owned_.back());
        }
#endif
        else if constexpr (std::is_same_v<P, cpu::task::XyzRecorderParams>)
        {
            // The trajectory sinks own their file handle and their own
            // stride gate, so they go in whole through the recorder slot
            // (plural) rather than through a driver-level cadence like
            // Thermo's. Both are mirrored: under the MPI launcher every rank
            // gathers its owned rows to rank 0, which alone writes.
            driver_.set_record(std::forward<Component>(comp));
        }
        else
        {
            static_assert(cpu::task::detail::unsupported_component_v<P>);
        }
        mirror_.push_back(MDComponentEntry{p, std::nullopt});
    }

    /// Escape hatch: explicit phase + order (maps to Driver::on(phase).add).
    template <typename Params, typename Component>
    void add_on_phase(const Params& p, Component comp, MDBinding binding)
    {
        require_configurable_("on(phase).add");
        driver_.on(binding.phase).add(std::move(comp), binding.order);
        mirror_.push_back(MDComponentEntry{p, binding});
    }

    /// @brief Reject a chargeless frame before an electrostatic run starts.
    ///
    /// At the C++ boundary `charge` is an optional per-atom column: `cpu::from_molpy` zero-fills
    /// it when the molpy Frame has none, and a missing column then looks like a neutral system. The
    /// molpy Frame is the last place where the absence is visible, so the binding refuses it here.
    /// An explicit zero `charge` column passes.
    ///
    /// @param frame Borrowed molpy Frame about to be advanced.
    /// @throws std::runtime_error for missing charge or electrode type inputs.
    void require_charge_column(const molrs::FrameRef& frame) const
    {
        if (charge_reader_ && !has_molpy_column(frame, "atoms", "type_id"))
        {
            throw std::runtime_error(std::string(charge_reader_) + " requires "
                                                                   "atoms.type_id. Add a UInt "
                                                                   "column of atom types before run().");
        }
        const bool needs_charge = (charge_reader_ != nullptr) || unmirrored_coulomb_ ||
                                  std::ranges::any_of(mirror_, is_coulomb_entry<MDComponentEntry>);
        if (!needs_charge || has_molpy_column(frame, "atoms", "charge"))
            return;
        if (charge_reader_)
        {
            throw std::runtime_error(std::string(charge_reader_) + " requires atoms.charge. Add "
                                                                   "charges in the Frame's source units before run(), "
                                                                   "including explicit zeros.");
        }
        throw std::runtime_error("this MD run requires charges but the molpy.Frame "
                                 "has no per-atom 'charge' column, so every charge would be taken "
                                 "as 0 e. Add the charges [e] before run(), e.g. "
                                 "frame[\"atoms\"].insert(\"charge\", q).");
    }

    void shutdown()
    {
        if (ended_)
            return;
        driver_.shutdown();
        ended_ = true;
    }

    void run(const nb::object& frame_obj, std::int64_t n_steps)
    {
        if (ended_)
            throw std::runtime_error("MD was shut down. Use a new MD for a new trajectory.");
        python::SoftRun soft_run(soft_terms);
        const cpu::task::LauncherGate gate;
        if (!gate.active())
        {
            run_local_(frame_obj, n_steps);
            // Armed only on a COMPLETED run: a run that threw (missing
            // integrator, chargeless frame, ...) left no compiled plan behind,
            // so the caller must still be able to finish configuring.
            ran_ = true;
            soft_run.success = true;
            return;
        }
#ifdef ATV_HAS_MPI
        if (!unmirrored_.empty())
            throw std::runtime_error("MD.run: the MPI launcher task payload cannot carry " + unmirrored_.front() +
                                     "; run without the launcher");
        cpu::task::TaskSpec spec(cpu::task::MDTask{mirror_, static_cast<std::int64_t>(n_steps),
                                                   driver_.capture_buffer_bytes(), driver_.units().style});
        auto fref = borrow_molpy_frame(frame_obj);
        require_charge_column(*fref);
        cpu::Frame work = cpu::from_molpy_for_run(*fref, driver_.units().name());
        // Checked before the dispatch: a rank that owns a massless atom would
        // throw alone while the others wait in a collective call. No mirrored
        // component places a zero-mass site.
        cpu::md::internal::require_masses(work, 0, "MD.run");
        const int n_import = work.nlocal();
        std::vector<TagInt> import_tags(static_cast<std::size_t>(std::max(n_import, 0)));
        if (n_import > 0)
            std::copy_n(work.span(kAtom_tag).data(), n_import, import_tags.begin());
        cpu::Frame result(0);
        {
            nb::gil_scoped_release release;
            cpu::task::TaskDispatcher dispatcher(MPI_COMM_WORLD);
            result = dispatcher.dispatch(spec, std::move(work)).frame;
        }
        result.restore_import_order(import_tags.data(), n_import);
        cpu::to_molpy(result, *fref);
        ran_ = true;
#endif
    }

    /// @brief Fix the ramp span of the thermostats and the NPT
    ///        `T_stop` ramp to `[nfirst, nlast]` for every trajectory.
    void set_run_span(BigInt nfirst, BigInt nlast)
    {
        require_configurable_("set_run_span");
        if (!berendsen_ && !npt_owned_ && langevin_owned_.empty() && rescale_owned_.empty())
        {
            throw std::runtime_error("set_run_span requires a Berendsen, TempRescale or Langevin "
                                     "thermostat or a NoseHooverNH "
                                     "integrator");
        }
        if (nlast <= nfirst)
            throw std::invalid_argument("run span nlast must be greater than nfirst");
        if (berendsen_)
            berendsen_->set_run_span(nfirst, nlast);
        if (npt_owned_)
            npt_owned_->set_run_span(nfirst, nlast);
        for (auto& langevin : langevin_owned_)
            langevin->set_run_span(nfirst, nlast);
        for (auto& bath : rescale_owned_)
            bath->set_run_span(nfirst, nlast);
        span_fixed_ = true;
    }

  private:
    // Registration and teardown hold the GIL. keep_alive keeps each
    // borrowed address valid until the owning handle is destroyed.
    inline static std::set<const cpu::md::RigidNVT*> attached_rigid_;
    const cpu::md::RigidNVT* rigid_ = nullptr;
    inline static std::set<const cpu::Component*> attached_solvers_;
    cpu::Component* electrode_solver_ = nullptr;
    python::ElectrodeAttachments<cpu::ElectrodeChargeObserver> charges_;
    std::set<const cpu::Component*> electrode_observers_;

    inline static std::set<const cpu::Component*> attached_components_;
    std::vector<const cpu::Component*> exclusive_components_;

    void attach_exclusive_(const cpu::Component& component, const std::string& name)
    {
        if (!attached_components_.insert(&component).second)
            throw std::invalid_argument(name + " already attached to MD");
        exclusive_components_.push_back(&component);
    }

    bool span_pending_ = false; ///< Only setup has run on this trajectory.
    bool span_fixed_ = false;   ///< `set_run_span` chose the ramp span

    /// @brief One `run()` without the launcher.
    ///
    /// Consecutive calls on the molpy.Frame the previous one returned,
    /// unedited, extend ONE trajectory (`cpu::md::MD::run` continuation): the
    /// integrator history and thermostat variables, the step count and the
    /// recorders' step axis carry over, as on CUDA. An edit to that frame
    /// (positions, velocities, charges, cell, population) reaches the engine
    /// frame as an input change, and the components that depend on it restart
    /// (`invalidate_inputs`). Another molpy.Frame is an independent simulation.
    /// A ramp span is `set_run_span`'s, else that of the run that starts a
    /// trajectory; a later chunk continues it (the CUDA handle's rule).
    void run_local_(const nb::object& frame_obj, std::int64_t n_steps)
    {
        auto frame = borrow_molpy_frame(frame_obj);
        if (charging_work_)
            require_charging_work_inputs(*frame, driver_.units().name());
        if (requires_velocity_)
        {
            for (const char* key : {"vx", "vy", "vz"})
            {
                if (!has_molpy_column(*frame, "atoms", key))
                {
                    throw std::invalid_argument(std::string("FixViscous: supply atoms.") + key +
                                                " in run units, even for zero velocity");
                }
            }
        }
        if (water_tags_)
            require_water_tags(*frame);
        if (requires_mass_ && !has_molpy_column(*frame, "atoms", "mass"))
        {
            throw std::runtime_error("FixGravity requires atoms.mass in run units. Before run(), "
                                     "use frame[\"atoms\"].insert(\"mass\", masses).");
        }
        require_charge_column(*frame);
        bool continued = work_ && frame_owner_.is(frame_obj);
#ifdef ATV_HAS_FEM
        cpu::Frame solid;
        if (has_solid_)
        {
            solid = read_solid_(*frame);
            if (continued && solid_written_.changes(solid, solid_shape_) != InputChange::None)
            {
                check_solid_edit_(solid);
                continued = false;
            }
        }
#endif
        cpu::Frame incoming = read_atoms_(*frame, frame_obj);
        if (streaming_ && work_ && !continued)
            throw std::invalid_argument("Trajectory observers require the same Frame. Use a fresh MD and observers.");
        auto* bo = dynamic_cast<cpu::md::ConstPotBO*>(electrode_solver_);
        if (bo)
            python::ConstPotBinding::bind_volumes(*bo, incoming, continued);
        std::unique_ptr<cpu::Frame> fresh;
        if (!span_fixed_ && (!continued || span_pending_))
        {
            span_pending_ = n_steps == 0;
            if (n_steps > 0)
            {
                if (berendsen_)
                    berendsen_->set_run_span(0, n_steps);
                for (auto& bath : rescale_owned_)
                    bath->set_run_span(0, n_steps);
            }
        }
        if (!continued)
        {
            // A new address: the driver tears the previous run down (it
            // compares the frame it was given), so the old engine frame
            // stays alive until this run has started.
            fresh = std::make_unique<cpu::Frame>(std::move(incoming));
            if (!span_fixed_)
            {
                if (npt_owned_)
                    npt_owned_->set_run_span(0, n_steps);
                for (auto& langevin : langevin_owned_)
                    langevin->set_run_span(0, n_steps);
            }
        }
        else
        {
            apply_edits_(incoming, bo);
            // Even edits to the solid alone can change the atoms during setup.
            // Until write-back succeeds, a retry must re-import the caller's state.
            writeback_pending_ = true;
        }
        cpu::Frame& target = fresh ? *fresh : *work_;
        if (fresh)
            remember_import_order_(target);
#ifdef ATV_HAS_FEM
        for (auto& [name, block] : solid.blocks)
        {
            if (name != "atoms")
                target.blocks.insert_or_assign(name, std::move(block));
        }
#endif
        {
            nb::gil_scoped_release release;
            for (auto* observer : charges_.observers)
                observer->prepare(n_steps, continued);
            driver_.run(target, n_steps);
        }
        if (fresh)
        {
            work_ = std::move(fresh);
            frame_owner_ = frame_obj;
        }
        // Owned rows may have been sorted spatially: write each atom back
        // to the row it came from, from a copy, so the engine keeps its
        // order (and its neighbor list) for the next chunk.
        cpu::Frame out(*work_);
        out.restore_import_order(import_tags_.data(), static_cast<int>(import_tags_.size()));
        cpu::to_molpy(out, *frame);
#ifdef ATV_HAS_FEM
        if (has_solid_)
        {
            cpu::solid_to_molpy(out, *frame);
            solid_written_.capture(cpu::solid_from_molpy(*frame), solid_shape_);
        }
#endif
        // As the next call will read it (converted to the run units).
        written_back_.capture(read_atoms_(*frame, frame_obj), cpu::FrameInputSnapshot::state_input);
        writeback_pending_ = false;
#ifdef ATV_HAS_IO
        for (auto& rec : mrec_owned_)
            rec->flush();
#endif
    }

    void apply_edits_(cpu::Frame& incoming, cpu::md::ConstPotBO* bo)
    {
        // Compare in import order so a permutation alone keeps the live frame.
        auto changes = written_back_.changes(incoming, cpu::FrameInputSnapshot::state_input);
        if (has_input_change(changes, InputChange::Identity) &&
            incoming.restore_import_order(import_tags_.data(), static_cast<int>(import_tags_.size())))
            changes = written_back_.changes(incoming, cpu::FrameInputSnapshot::state_input);
        // After a rejected edit the caller may restore exactly the last
        // written values while the engine still holds the rejected ones.
        if (changes == InputChange::None && !writeback_pending_)
            return;
        if (streaming_)
            throw std::invalid_argument("Use an unedited Frame or start a new MD with fresh trajectory observers.");
        if (!driver_.supports_input_changes(changes))
            throw std::runtime_error("MD: cannot refresh changed inputs. Restore them or use a fresh Frame.");

        // Match engine rows before the runtime compares its own checkpoint.
        const bool same_atoms = incoming.restore_import_order(work_->span(kAtom_tag).data(), work_->nlocal());
        *work_ = std::move(incoming);
        if (!same_atoms)
        {
            remember_import_order_(*work_);
            if (bo)
                python::ConstPotBinding::bind_volumes(*bo, *work_, false);
        }
    }

    void remember_import_order_(const cpu::Frame& f)
    {
        import_tags_.assign(f.span(kAtom_tag).data(), f.span(kAtom_tag).data() + f.nlocal());
    }

    /// True once a `run()` has completed; see `require_configurable_`.
    bool ran_ = false;
    std::vector<std::string> unmirrored_;
    /// Local charge readers supplement the mirror scan in require_charge_column.
    bool unmirrored_coulomb_ = false;
    std::array<bool, 3> reflecting_{};
    std::array<bool, 3> open_axes_{};
    bool requires_mass_ = false;
    bool water_tags_ = false;
    bool requires_velocity_ = false;
    const char* charge_reader_ = nullptr;
};

cpu::md::GaussKind gauss_kind(const std::string& name)
{
    if (name == "kinetic")
        return cpu::md::GaussKind::Kinetic;
    if (name == "flow")
        return cpu::md::GaussKind::Flow;
    if (name == "transverse")
        return cpu::md::GaussKind::Transverse;
    throw nb::value_error(
        ("GaussThermostat: kind must be 'kinetic', 'flow' or 'transverse', got '" + name + "'").c_str());
}

cpu::md::FixSmdCvel::Direction smd_direction(const std::array<nb::object, 3>& direction)
{
    using Pull = cpu::md::FixSmdCvel;
    Pull::Direction axes{};
    for (int j = 0; j < 3; ++j)
    {
        const auto& value = direction[j];
        if (value.is_none())
            continue;
        if (nb::isinstance<nb::str>(value))
        {
            if (nb::cast<std::string>(value) != "auto")
                throw std::invalid_argument("FixSMD: the only direction keyword is 'auto'");
            axes[j] = Pull::Axis::automatic;
            continue;
        }
        double coordinate = 0;
        if (nb::isinstance<nb::bool_>(value) || !nb::try_cast(value, coordinate))
            throw std::invalid_argument("FixSMD: use a number, 'auto' or None per axis");
        axes[j] = coordinate;
    }
    return axes;
}

cpu::md::FixRecenter::Target recenter_target(const std::array<nb::object, 3>& target)
{
    using Recenter = cpu::md::FixRecenter;
    Recenter::Target axes{};
    for (int d = 0; d < 3; ++d)
    {
        const auto& value = target[d];
        if (value.is_none())
            continue;
        if (nb::isinstance<nb::str>(value) && nb::cast<std::string>(value) == "INIT")
        {
            axes[d] = Recenter::Axis::initial;
            continue;
        }
        double coordinate = 0;
        if (nb::isinstance<nb::bool_>(value) || !nb::try_cast(value, coordinate))
            throw std::invalid_argument("FixRecenter: use a coordinate, 'INIT' or None per axis");
        axes[d] = coordinate;
    }
    return axes;
}

nb::tuple recenter_axes(const cpu::md::FixRecenter& fix)
{
    using Axis = cpu::md::FixRecenter::Axis;
    nb::list axes;
    for (const auto& axis : fix.target())
    {
        if (const auto* coordinate = std::get_if<double>(&axis))
        {
            axes.append(*coordinate);
        }
        else if (std::get<Axis>(axis) == Axis::initial)
        {
            axes.append("INIT");
        }
        else
        {
            axes.append(nb::none());
        }
    }
    return nb::tuple(axes);
}

nb::object wall_ramp(const cpu::md::FixWallLJ93& face)
{
    const auto& ramp = face.ramp();
    if (!ramp)
        return nb::none();
    return nb::make_tuple(ramp->stop, ramp->first, ramp->last);
}

nb::object spring_ramp(const cpu::md::FixSpringSelf& spring)
{
    const auto& ramp = spring.ramp();
    if (!ramp)
    {
        return nb::none();
    }
    return nb::make_tuple(ramp->stop, ramp->first, ramp->last);
}

struct MdPhaseBuilder
{
    MdHandle* handle;
    ATV::md::Phase phase;
};

} // namespace

void bind_md(nb::module_& m)
{
    ATV::python::bind_virtual_sites<cpu::md::VirtualSites>(m, "VirtualSites");

    ATV::python::bind_qeq<cpu::md::QEq>(m, "QEq");

    double constraint_tolerance = cpu::md::FixRattle::default_tolerance();
#ifdef ATV_CUDA_PRECISION_SINGLE
    // One parameter object serves both backends; its default must be
    // representable by either integration precision.
    constraint_tolerance = std::max(constraint_tolerance, 64.0 * std::numeric_limits<float>::epsilon());
#endif
    nb::class_<cpu::task::FixShakeParams>(m, "FixShake",
                                          "Force-level SHAKE distance constraints with constraint virial.")
        .def(nb::init<double, double, int>(), nb::arg("dt"), nb::arg("tolerance") = constraint_tolerance,
             nb::arg("max_iter") = 500)
        .def("constrain_bond", &cpu::task::FixShakeParams::constrain_bond, nb::arg("bond_type"), nb::arg("length"))
        .def("constrain_angle", &cpu::task::FixShakeParams::constrain_angle, nb::arg("angle_type"),
             nb::arg("distance_13"));
    nb::class_<cpu::task::FixRattleParams>(m, "FixRattle",
                                           "RATTLE distance constraints: positions, tangent velocities and "
                                           "constraint virial. On one CPU rank or one GPU, start with run(frame, "
                                           "0) to "
                                           "project positions and velocities before the first force evaluation.")
        .def(nb::init<double, double, int>(), nb::arg("dt"), nb::arg("tolerance") = constraint_tolerance,
             nb::arg("max_iter") = 500)
        .def("constrain_bond", &cpu::task::FixRattleParams::constrain_bond, nb::arg("bond_type"), nb::arg("length"))
        .def("constrain_angle", &cpu::task::FixRattleParams::constrain_angle, nb::arg("angle_type"),
             nb::arg("distance_13"));
    nb::class_<cpu::md::FixSettle>(m, "FixSettle",
                                   "Analytic rigid water constraints. dt and distances use run units "
                                   "(fs and angstroms in real units). Register disjoint waters with "
                                   "equal hydrogen masses before set_observer copies the configuration.")
        .def(nb::init<double, double, double>(), nb::arg("dt"), nb::arg("d_oh") = 0.9572, nb::arg("d_hh") = 1.5139)
        .def("add_water", &cpu::md::FixSettle::add_water, nb::arg("tag_O"), nb::arg("tag_H1"), nb::arg("tag_H2"),
             "Register oxygen and two hydrogens by stable atom tags.");
    nb::class_<cpu::task::FixLincsParams>(m, "FixLincs",
                                          "LINCS distance constraints (CPU): RATTLE's position and velocity "
                                          "stages solved by a matrix expansion of the given order, iterated "
                                          "to the tolerance.")
        .def(nb::init<double, double, int, int>(), nb::arg("dt"), nb::arg("tolerance") = constraint_tolerance,
             nb::arg("max_iter") = 500, nb::arg("order") = 4)
        .def(
            "constrain_bond",
            [](cpu::task::FixLincsParams& self, int bond_type, double length) {
                self.constrain_bond(bond_type, length);
            },
            nb::arg("bond_type"), nb::arg("length"))
        .def(
            "constrain_angle",
            [](cpu::task::FixLincsParams& self, int angle_type, double distance_13) {
                self.constrain_angle(angle_type, distance_13);
            },
            nb::arg("angle_type"), nb::arg("distance_13"));

    nb::enum_<md::Phase>(m, "Phase", "MD phase sequence.")
        .value("initial_integrate", md::Phase::initial_integrate)
        .value("pre_force", md::Phase::pre_force)
        .value("force", md::Phase::force)
        .value("post_force", md::Phase::post_force)
        .value("final_integrate", md::Phase::final_integrate)
        .value("end_of_step", md::Phase::end_of_step);

    // ── Component params (TaskSpec allow-list = binding surface) ──

    nb::class_<cpu::md::Brownian, cpu::Component>(m, "Brownian",
                                                  "Overdamped Gaussian position steps in run units. Velocities stay "
                                                  "unchanged. Noise depends on seed, atom tag and absolute step.")
        .def(nb::init<double, double, double, std::uint64_t>(), nb::arg("dt"), nb::arg("D"),
             nb::arg("temperature") = 300.0, nb::arg("seed") = 1)
        .def_prop_ro("dt", &cpu::md::Brownian::dt, "Timestep [time].")
        .def_prop_ro("D", &cpu::md::Brownian::D, "Diffusion coefficient [length²/time].");

    using Selector = cpu::md::AdaptiveTimestep;
    nb::class_<Selector>(m, "AdaptiveTimestep", "Read-only interval limits owned by MD.")
        .def_prop_ro("xmax", &Selector::xmax, "Displacement limit in run length units.")
        .def_prop_ro("every", &Selector::frequency, "Completed steps between estimates.")
        .def_prop_ro("tmin", &Selector::tmin, "Optional lower bound in run time units.")
        .def_prop_ro("tmax", &Selector::tmax, "Optional upper bound in run time units.")
        .def_prop_ro("emax", &Selector::emax, "Optional work limit in run energy units.")
        .def_prop_ro("group_mask", &Selector::group_mask, "Selection bits or None for all integrated atoms.");

    nb::class_<cpu::task::VelocityVerletParams>(m, "VelocityVerlet", "Symplectic velocity-Verlet integrator.")
        .def(
            "__init__",
            [](cpu::task::VelocityVerletParams* p, double dt) { new (p) cpu::task::VelocityVerletParams{dt}; },
            nb::arg("dt"), "Construct with timestep dt [time].");

    nb::class_<cpu::md::RigidNVT, cpu::Component>(
        m, "RigidNVT",
        "Fixed-cell rigid dynamics with separate global translation and rotation chains. "
        "Supply positive atoms.body_id values, masses and image flags for split bodies. "
        "Attach each instance to only one live MD driver. Geometry edits preserve both chains. "
        "Translations and cell edits that leave unwrapped offsets and velocities unchanged "
        "preserve the body axes and momenta. "
        "Body velocities are in ascending ID order and all outputs use run units.")
        .def(nb::init<double, double, double, int, int, int>(), nb::arg("temperature"), nb::arg("tau"), nb::arg("dt"),
             nb::arg("tchain") = 10, nb::arg("titer") = 1, nb::arg("order") = 3)
        .def_prop_ro("target_temperature", &cpu::md::RigidNVT::target_temperature)
        .def_prop_ro("tau", &cpu::md::RigidNVT::tau)
        .def_prop_ro("dt", &cpu::md::RigidNVT::timestep)
        .def_prop_ro("tchain", &cpu::md::RigidNVT::tchain)
        .def_prop_ro("titer", &cpu::md::RigidNVT::titer)
        .def_prop_ro("order", &cpu::md::RigidNVT::order)
        .def_prop_ro("body_ids", &cpu::md::RigidNVT::body_ids)
        .def_prop_ro("com_velocities", &cpu::md::RigidNVT::com_velocities)
        .def_prop_ro("angular_velocities", &cpu::md::RigidNVT::angular_velocities)
        .def_prop_ro("translational_energy", &cpu::md::RigidNVT::translational_energy)
        .def_prop_ro("rotational_energy", &cpu::md::RigidNVT::rotational_energy)
        .def_prop_ro("temperature", &cpu::md::RigidNVT::temperature,
                     "Constrained kinetic temperature, subtracting three overall translations.");

    nb::class_<ATV::md::NvtSllodSpec>(m, "NvtSllod",
                                      "NVT SLLOD integrator at a constant engineering strain rate.\n\n"
                                      "Replaces VelocityVerlet and thermostats peculiar velocities itself. "
                                      "Do not add NoseHoover or Langevin beside it. `direction` is the Voigt "
                                      "index 0..5: x, y, z, yz, xz, xy. `rate` is the engineering strain "
                                      "rate [1/time]. Supply peculiar velocities on a fresh Frame. "
                                      "The first step adds streaming once and subsequent blocks take "
                                      "laboratory velocities. Keep the same Frame to continue the strain "
                                      "clock and Nose-Hoover chain (`tchain` links, default 1). A tilt "
                                      "beyond half an edge flips after the next drift, even across "
                                      "zero-step calls. Use a fresh Frame to change cell or identity.\n\n"
                                      "This record is not part of the MPI task payload. `MD.run` under the "
                                      "launcher rejects it.")
        .def(
            "__init__",
            [](ATV::md::NvtSllodSpec* p, double temperature, double tau, double dt, double rate, int direction,
               int tchain,
               bool psllod) { new (p) ATV::md::NvtSllodSpec{temperature, tau, dt, rate, direction, tchain, psllod}; },
            nb::arg("temperature"), nb::arg("tau"), nb::arg("dt"), nb::arg("rate"), nb::arg("direction"),
            nb::arg("tchain") = 1, nb::arg("psllod") = false,
            "temperature [temperature], tau [time], dt [time], engineering "
            "rate [1/time], direction 0..5, chain length tchain. Supply peculiar velocities. "
            "psllod=True couples the velocity gradient to laboratory velocities.")
        .def_ro("psllod", &ATV::md::NvtSllodSpec::psllod, "True for p-SLLOD, false for plain SLLOD.");

    ATV::python::bind_charging_work<cpu::electrodes::ChargingWork>(m, "ChargingWork", "cpu");
    ATV::python::bind_dfield<cpu::md::FixDfield>(m, "FixDfield", "cpu");

    using Gravity = cpu::md::FixGravity;
    nb::class_<Gravity>(m, "FixGravity",
                        "Uniform gravity requires atoms.mass. Supply signed force per "
                        "mass and a nonzero direction, normalized internally.")
        .def(nb::init<double, double, double, double>(), nb::arg("magnitude"), nb::arg("dx"), nb::arg("dy"),
             nb::arg("dz"))
        .def_prop_ro("last_energy", &Gravity::last_energy, "Potential energy from stored positions in run units.");

    using Wave = cpu::md::FixOscillatingEfield;
    nb::class_<Wave>(
        m, "FixOscillatingEfield",
        "Uniform cosine field on charged atoms in an orthorhombic box. "
        "Amplitudes use run field units, the period run time units and the phase radians. "
        "The setters may be called between local CPU MD runs. The field follows elapsed time across interval changes.")
        .def(nb::init<double, double, double, double, double, double>(), nb::arg("Ex0"), nb::arg("Ey0"), nb::arg("Ez0"),
             nb::arg("period"), nb::arg("dt"), nb::arg("phase") = 0.)
        .def("set_field", &Wave::set_field, nb::arg("Ex0"), nb::arg("Ey0"), nb::arg("Ez0"), "Set the amplitudes.")
        .def("set_waveform", &Wave::set_waveform, nb::arg("period"), nb::arg("phase") = 0.,
             "Set the period > 0 and the phase.")
        .def_prop_ro("Ex0", &Wave::Ex0)
        .def_prop_ro("Ey0", &Wave::Ey0)
        .def_prop_ro("Ez0", &Wave::Ez0)
        .def_prop_ro("period", &Wave::period)
        .def_prop_ro("phase", &Wave::phase)
        .def_prop_ro("timestep", &Wave::timestep, "Effective timestep in run time units.")
        .def("set_timestep", &Wave::set_timestep, nb::arg("dt"),
             "Set a positive timestep when no integrator publishes one.");

    nb::class_<cpu::task::FixEfieldParams>(m, "FixEfield",
                                           "Constant uniform electric field (run units).\n\n"
                                           "A force source for MD.set_evaluator on CPU and CUDA: F_i += q_i E, "
                                           "with E in the run's electric-field unit (V/A for units real and "
                                           "metal). The energy U = -sum_i q_i E . r_i^u uses unwrapped "
                                           "coordinates r^u = r + H n through the frame's image flags; it drifts "
                                           "by the work the field does on migrating ions and is not a bounded "
                                           "potential under PBC. No virial is added. Needs a per-atom 'charge' "
                                           "column [charge].")
        .def(
            "__init__",
            [](cpu::task::FixEfieldParams* p, double Ex, double Ey, double Ez) {
                new (p) cpu::task::FixEfieldParams{Ex, Ey, Ez};
            },
            nb::arg("Ex"), nb::arg("Ey"), nb::arg("Ez"),
            "Construct with the field components Ex, Ey, Ez [run electric "
            "field].")
        .def_ro("Ex", &cpu::task::FixEfieldParams::Ex, "Field x [run electric field].")
        .def_ro("Ey", &cpu::task::FixEfieldParams::Ey, "Field y [run electric field].")
        .def_ro("Ez", &cpu::task::FixEfieldParams::Ez, "Field z [run electric field].");

    nb::class_<cpu::md::GaussThermostat>(m, "GaussThermostat",
                                         "Gauss least-constraint kinetic thermostat for GearPC (Petravic & "
                                         "Delhommelle, J. Chem. Phys. 118, 7477 (2003)): v' = F/m - alpha w "
                                         "with alpha = sum m w.a / sum m w^2, w the peculiar velocity of the "
                                         "constrained components and a the total acceleration (an applied "
                                         "field included). The constrained kinetic energy stays exactly at "
                                         "dof k_B T / 2.\n\n"
                                         "  kind 'kinetic'    eq. (9): every axis relative to the centre of "
                                         "mass, 3N-3 dof.\n"
                                         "  kind 'flow'       eqs. (3), (4), (10): along `axis` relative to "
                                         "each species' mean velocity (the frame's type column; the species "
                                         "flows are not thermostatted), barycentric on the other axes, "
                                         "3N-2-n_species dof.\n"
                                         "  kind 'transverse' eq. (11): `axis` free, the other two axes "
                                         "barycentric, 2N-2 dof.\n\n"
                                         "The paper normalises temperatures by 3N instead of these dof.")
        .def(
            "__init__",
            [](cpu::md::GaussThermostat* p, const std::string& kind, double temperature, int axis) {
                const auto k = gauss_kind(kind);
                if (axis < 0 || axis > 2)
                    throw nb::value_error("GaussThermostat: axis must be 0, 1 or 2");
                new (p) cpu::md::GaussThermostat{k, temperature, axis};
            },
            nb::arg("kind"), nb::arg("temperature"), nb::arg("axis") = 0,
            "kind 'kinetic' | 'flow' | 'transverse', target temperature "
            "[temperature], field axis 0..2 (flow / transverse).")
        .def_ro("temperature", &cpu::md::GaussThermostat::temperature, "Target temperature [temperature].")
        .def_ro("axis", &cpu::md::GaussThermostat::axis, "Field axis.");

    nb::class_<cpu::md::ConfigurationalThermostat>(m, "ConfigurationalThermostat",
                                                   "Configurational Nose-Hoover thermostat for GearPC, Braga & Travis, "
                                                   "J. Chem. Phys. 123, 134101 (2005): r' = v + xi F, "
                                                   "xi' = (sum F^2 - k_B T0 sum lap U) / Q, with F the force of the "
                                                   "interaction potential (FixEfield excluded); the sums, never their "
                                                   "instantaneous ratio, enter, so a negative sum lap U is a valid "
                                                   "state. The run samples exp(-U/k_B T0), so the configurational "
                                                   "temperature <sum F^2> / (k_B <sum lap U>) relaxes to T0. Every "
                                                   "force term must "
                                                   "supply its curvature: PairBorn, CoulLong and KSpaceEwald do; "
                                                   "KSpacePME and KSpacePPPM do not and are refused.")
        .def(
            "__init__",
            [](cpu::md::ConfigurationalThermostat* p, double temperature, double Q) {
                new (p) cpu::md::ConfigurationalThermostat{temperature, Q};
            },
            nb::arg("temperature"), nb::arg("Q"),
            "Target T0 [temperature] and thermostat mass Q "
            "[energy^3 time^2/length^4]; xi carries "
            "length^2/(energy time).")
        .def_ro("temperature", &cpu::md::ConfigurationalThermostat::temperature, "Target temperature [temperature].")
        .def_ro("Q", &cpu::md::ConfigurationalThermostat::Q, "Thermostat mass [energy^3 time^2/length^4].");

    nb::class_<cpu::md::NVELimit, cpu::Component>(m, "NVELimit",
                                                  "Velocity Verlet with a displacement cap after each half-kick. "
                                                  "Clipping changes kinetic energy. The MPI launcher cannot carry it.")
        .def(nb::init<double, double>(), nb::arg("dt"), nb::arg("xmax"),
             "Positive finite timestep dt [time] and maximum displacement "
             "xmax [distance] in the run's units.")
        .def_prop_ro("dt", &cpu::md::NVELimit::timestep, "Timestep [time].");

    nb::class_<cpu::md::GearPC, cpu::Component>(m, "GearPC",
                                                "Fifth-order Gear predictor-corrector integrator on the first-order "
                                                "equations of motion (r, v), Gear's first-order corrector "
                                                "(95/288, 1, 25/24, 35/72, 5/48, 1/120). Replaces VelocityVerlet; "
                                                "without a thermostat the motion is adiabatic, with GaussThermostat "
                                                "or ConfigurationalThermostat the thermostat is inside the step, so "
                                                "do not add another thermostat. One force evaluation per step, at "
                                                "the predicted positions. The higher derivatives start at zero (a "
                                                "one-time start-up transient). Stable only for omega*dt < 0.114 on a "
                                                "mode of angular frequency omega: 1 fs for molten NaCl, not 2 fs. "
                                                "CPU only; spatial decomposition and constraints are refused. The "
                                                "MD driver borrows this object, so its "
                                                "diagnostics stay readable here. Not carried by the MPI task "
                                                "payload.")
        .def(nb::init<double>(), nb::arg("dt"), "Adiabatic, timestep dt [time].")
        .def(nb::init<double, cpu::md::GaussThermostat>(), nb::arg("dt"), nb::arg("thermostat"),
             "Timestep dt [time] with a Gauss thermostat.")
        .def(nb::init<double, cpu::md::ConfigurationalThermostat>(), nb::arg("dt"), nb::arg("thermostat"),
             "Timestep dt [time] with the configurational thermostat.")
        .def_prop_ro("dt", &cpu::md::GearPC::timestep, "Timestep [time].")
        .def_prop_ro("constraint_drift", &cpu::md::GearPC::constraint_drift,
                     "Relative constrained kinetic energy |K/K0 - 1| the last "
                     "Gauss projection removed (truncation diagnostic).")
        .def_prop_ro("gauss_multiplier", &cpu::md::GearPC::gauss_multiplier,
                     "Gauss multiplier alpha [1/time] at the last step.")
        .def_prop_ro("xi", &cpu::md::GearPC::xi,
                     "Configurational thermostat variable xi "
                     "[length^2/(energy time)].")
        .def_prop_ro("configurational_temperature", &cpu::md::GearPC::configurational_temperature,
                     "T_C1 [temperature] at the last predicted state "
                     "(configurational thermostat only).");

    ATV::python::bind_voronoi_volume<cpu::VoronoiVolume>(m, "VoronoiVolume");

    using cpu::SpeciesDensityProfile;
    nb::class_<SpeciesDensityProfile, cpu::Component>(
        m, "SpeciesDensityProfile",
        "Bin distinct atoms.type_id values in [z_min, z_max) at step end. "
        "Lengths use run units. Snapshot rows follow species_types.")
        .def(nb::init<std::vector<int>, int, double, double>(), nb::arg("species_types"), nb::arg("n_bins"),
             nb::arg("z_min"), nb::arg("z_max"))
        .def_prop_ro("n_species", &SpeciesDensityProfile::n_species, "Number of selected types.")
        .def_prop_ro("n_bins", &SpeciesDensityProfile::n_bins, "Bins per type.")
        .def_prop_ro("dz", &SpeciesDensityProfile::dz, "Bin width [length].")
        .def_prop_ro("n_samples", &SpeciesDensityProfile::n_samples, "Steps since reset.")
        .def("z_center", &SpeciesDensityProfile::z_center, nb::arg("i"), "Center of zero-based bin i [length].")
        .def_prop_ro(
            "species_types",
            [](const SpeciesDensityProfile& p) {
                std::vector<int> types(p.n_species());
                for (std::size_t s = 0; s < types.size(); ++s)
                    types[s] = p.species_type(s);
                return types;
            },
            "Type IDs in constructor order.")
        .def_prop_ro(
            "binned_counts",
            [](const SpeciesDensityProfile& p) {
                std::vector<long> counts(p.n_species());
                for (std::size_t s = 0; s < counts.size(); ++s)
                    counts[s] = p.binned_count(s);
                return counts;
            },
            "Last in-window atom totals per type.")
        .def_prop_ro(
            "density",
            [](const SpeciesDensityProfile& p) {
                std::vector<std::vector<double>> rows(p.n_species());
                for (std::size_t s = 0; s < rows.size(); ++s)
                    rows[s].assign(p.density(s), p.density(s) + p.n_bins());
                return rows;
            },
            "Last number density by type and bin [length^-3].")
        .def_prop_ro(
            "mean_density",
            [](const SpeciesDensityProfile& p) {
                std::vector<std::vector<double>> rows(p.n_species());
                for (std::size_t s = 0; s < rows.size(); ++s)
                {
                    rows[s].reserve(p.n_bins());
                    for (int i = 0; i < p.n_bins(); ++i)
                        rows[s].push_back(p.mean_density(s, i));
                }
                return rows;
            },
            "Mean of individually normalized snapshots [length^-3].")
        .def("reset", &SpeciesDensityProfile::reset, "Clear the mean and sample count, retaining the last snapshot.");

    using cpu::md::ClassicalPolarization;
    nb::class_<ClassicalPolarization, cpu::Component>(
        m, "ClassicalPolarization",
        "Sample the unwrapped charge moment after each MD step. Requires "
        "atoms.charge and a positive cell volume. Results use the run units.")
        .def(nb::init<>())
        .def_prop_ro("dipole", &ClassicalPolarization::dipole, "Last dipole (x, y, z) [charge times length].")
        .def_prop_ro("polarization", &ClassicalPolarization::P, "Last dipole per volume (x, y, z) [charge/length²].")
        .def_prop_ro("px", &ClassicalPolarization::Px, "Polarization along x.")
        .def_prop_ro("py", &ClassicalPolarization::Py, "Polarization along y.")
        .def_prop_ro("pz", &ClassicalPolarization::Pz, "Polarization along z.");

    using cpu::PotentialProfile;
    nb::class_<PotentialProfile, cpu::Component>(m, "PotentialProfile",
                                                 "Sample planar Poisson profiles at each step of local MD. Supply "
                                                 "atoms.charge and an orthorhombic box with finite, positive xy area. "
                                                 "Use finite bounds and a finite, positive bin width. Bins cover "
                                                 "[z_min, z_max) in run lengths. Field and potential start at zero "
                                                 "on the left. Each profile read returns a list snapshot in run units.")
        .def(nb::init<int, double, double>(), nb::arg("n_bins"), nb::arg("z_min"), nb::arg("z_max"))
        .def_prop_ro("n_bins", &PotentialProfile::n_bins, "Number of bins.")
        .def_prop_ro("z_min", &PotentialProfile::z_min, "Left edge [length].")
        .def_prop_ro("z_max", &PotentialProfile::z_max, "Right edge [length].")
        .def_prop_ro("dz", &PotentialProfile::dz, "Bin width [length].")
        .def("z_center", &PotentialProfile::z_center, nb::arg("i"), "Center [length] of zero-based bin i.")
        .def_prop_ro("rho", &PotentialProfile::rho, "Charge density [charge/volume].")
        .def_prop_ro("field", &PotentialProfile::field, "Center field [potential/length].")
        .def_prop_ro("psi", &PotentialProfile::psi, "Center potential [potential].")
        .def_prop_ro("potential_drop", &PotentialProfile::potential_drop,
                     "Right minus left edge potential, also in Frame metadata.");

    using Joint = cpu::md::DipoleElectrodeJoint;
    auto joint_class = nb::class_<Joint>(m, "DipoleElectrodeJoint",
                                         "Joint electrode charges and induced dipoles. Supply beta, cutoff and "
                                         "accuracy for neutral Ewald forces and energy including applied work. "
                                         "Boundary.slab opens z and needs a NeighborList covering cutoff.");
    nb::enum_<Joint::Boundary>(joint_class, "Boundary")
        .value("conducting", Joint::Boundary::conducting)
        .value("slab", Joint::Boundary::slab);
    joint_class.def(nb::init<double, std::vector<double>>(), nb::arg("eta"), nb::arg("alpha_by_type"))
        .def(nb::init<double, std::vector<double>, double, double, double, Joint::Boundary>(), nb::arg("eta"),
             nb::arg("alpha_by_type"), nb::arg("beta"), nb::arg("cutoff"), nb::arg("accuracy"),
             nb::arg("boundary") = Joint::Boundary::conducting)
        .def("add_electrode", &Joint::add_electrode, nb::arg("type"), nb::arg("psi"))
        .def("total_charge", &Joint::total_charge)
        .def("set_thole", &Joint::set_thole, nb::arg("a"), "Set the dimensionless Thole damping (zero disables it).")
        .def("set_convergence", &Joint::set_convergence, nb::arg("tol"), nb::arg("dipole_tol") = nb::none(),
             "Bound absolute changes in charge [e] and dipole [e·Å]. The inner dipole tolerance defaults to tol. "
             "Direct Ewald uses tol for both potential and field stationarity errors.")
        .def("set_max_iter", &Joint::set_max_iter, nb::arg("max_iter"), nb::arg("dipole_max_iter") = nb::none(),
             "Set the limit of the outer iteration. The dipole solve gets twice as many unless dipole_max_iter is "
             "given.")
        .def("set_electroneutrality", &Joint::set_electroneutrality, nb::arg("on"),
             "Project electrode charge to zero in finite mode. Ewald always neutralizes the entire system.")
        .def("set_xy_image_range", &Joint::set_xy_image_range, nb::arg("range"),
             "Sum this many periodic images on each side along x and y.")
        .def_prop_ro("boundary", &Joint::boundary, "Ewald boundary, or None for the finite-cell iteration.")
        .def("set_rebuild_matrix_every_step", &Joint::set_rebuild_matrix_every_step, nb::arg("rebuild"),
             "Enable for moving electrodes with the two-argument constructor. The periodic solve always rebuilds.")
        .def_prop_ro("rebuild_matrix_every_step", &Joint::rebuild_matrix_every_step,
                     "Whether to rebuild the minimum-image electrode matrix each step (default False).")
        .def_prop_ro("thole_a", &Joint::thole_a)
        .def_prop_ro("tol", &Joint::tol)
        .def_prop_ro("dipole_tol", &Joint::dipole_tol)
        .def_prop_ro("max_iter", &Joint::max_iter)
        .def_prop_ro("electroneutrality", &Joint::electroneutrality)
        .def_prop_ro("xy_image_range", &Joint::xy_image_range)
        .def_prop_ro("neutrality_residual", &Joint::neutrality_residual)
        .def_prop_ro("charge_residual", &Joint::charge_residual)
        .def_prop_ro("dipole_residual", &Joint::dipole_residual)
        .def_prop_ro("last_mu", &Joint::last_mu,
                     "Induced dipoles [e·Å] of the last solve, packed xyz in ascending order of the atom tags.")
        .def_prop_ro("charging_work", &Joint::charging_work)
        .def_prop_ro("last_joint_iters", &Joint::last_joint_iters)
        .def_prop_ro("last_joint_converged", &Joint::last_joint_converged)
        .def_prop_ro("n_electrode", &Joint::n_electrode);

    using ASPC = cpu::electrodes::ChargeASPC;
    nb::class_<ASPC>(m, "ChargeASPC",
                     "Standalone electrode charge predictor of order K from 0 to 30 (default 2). "
                     "Order zero repeats the latest sample. Orders above 30 raise OverflowError.")
        .def(nb::init<int>(), nb::arg("order") = 2)
        .def_prop_ro("order", &ASPC::order, "K, requiring K+1 samples.")
        .def_prop_ro("history_size", &ASPC::history_size, "Stored samples, including the spare slot (up to K+2).")
        .def("coefficient", &ASPC::coefficient, nb::arg("k"), "Weight at index k, from oldest (0) to newest (K).")
        .def("record", &ASPC::record, nb::arg("charges"), "Append one charge vector [e] in consistent site order.")
        .def("reset", &ASPC::reset, "Clear history and forget the site count.")
        .def("predict", &predict_charges, "Return predicted charges [e] or None until K+1 samples are available.");

    using BO = cpu::md::ConstPotBO;
    nb::class_<BO, cpu::Component>(m, "ConstPotBO",
                                   "CPU Gaussian electrode solve before forces at fixed potential or "
                                   "charge. "
                                   "Register each electrode type once before running. Each type must "
                                   "occur among owned atoms in the Frame. "
                                   "A solver can be attached to only one live MD driver.")
        .def(nb::init<double>(), nb::arg("eta"), "Shared Gaussian width [1/Å].")
        .def(nb::init<double, double, double, double>(), nb::arg("eta"), nb::arg("alpha"), nb::arg("cutoff"),
             nb::arg("accuracy"),
             "Neutral xy-periodic slab with open z. Width and split in inverse "
             "Å, minimum real radius in Å, dimensionless Gaussian tail. "
             "Includes all Coulomb interactions.")
        .def("set_solver", &set_electrode_solver, nb::arg("solver"),
             "Select 'cholesky' (default) or 'cg'. Both solve in the neutral subspace for slabs.")
        .def_prop_ro("solver", &electrode_solver_name, "Selected linear solver.")
        .def("set_convergence", &BO::set_convergence, nb::arg("tol"),
             "Set the relative CG residual tolerance. Tightening it refreshes finite-cell constraint responses "
             "on the next CG solve. Slabs also cap the recomputed reduced residual at 1e-12 in run potential units.")
        .def("set_max_iter", &BO::set_max_iter, nb::arg("max_iter"),
             "Set the CG iteration limit. Failure raises RuntimeError before charge write-back.")
        .def_prop_ro("tol", &BO::tol, "Relative CG residual tolerance.")
        .def_prop_ro("max_iter", &BO::max_iter, "Maximum iterations per CG solve.")
        .def_prop_ro("last_iters", &BO::last_iters,
                     "Last primary CG iteration count, zero for Cholesky. Changing the predictor order preserves it.")
        .def("set_predictor", &BO::set_predictor, nb::arg("order"),
             "Use K+1 converged physical steps to seed CG for orders K from 1 to 30. "
             "Cold slab CG shares the compensating charge equally. Warm guesses match the current total. "
             "Changing K, including disabling prediction with zero, immediately clears history, "
             "last_used_predictor and last_slab_guess but preserves last_iters. Setting the same K "
             "preserves history and all diagnostics. Orders above 30 raise OverflowError.")
        .def_prop_ro("predictor_order", &BO::predictor_order, "ASPC order K, zero by default.")
        .def_prop_ro("predictor_history_size", &BO::predictor_history_size,
                     "Stored physical slab or unconstrained finite-cell solutions, up to K+2 including the spare slot.")
        .def_prop_ro("last_used_predictor", &BO::last_used_predictor,
                     "Whether ASPC seeded the last primary CG solve. Changing the predictor order "
                     "immediately resets this flag to False.")
        .def_prop_ro("last_slab_guess", &BO::last_slab_guess,
                     "Copy of the projected ASPC charges [e] in ascending tag order, empty unless ASPC seeded slab CG. "
                     "Changing the predictor order immediately clears the guess.")
        .def("set_thomas_fermi", nb::overload_cast<double, double>(&BO::set_thomas_fermi), nb::arg("l_tf"),
             nb::arg("site_density"),
             "Set Thomas–Fermi screening length [Å] and common site density [1/Å³]. "
             "Replaces site volumes. Both values must be finite and nonnegative. Positive length requires positive "
             "density.")
        .def("set_thomas_fermi", nb::overload_cast<double, std::vector<double>>(&BO::set_thomas_fermi), nb::arg("l_tf"),
             nb::arg("site_volume"),
             "Set Thomas–Fermi screening length [Å] and static volumes [Å³] in owned input-row order. "
             "Replaces the common density. Each new list follows the tags entering the next run, even on a reused "
             "Frame. "
             "Zero length disables screening. For positive length, run checks the list size and "
             "requires finite positive volumes on electrode rows only.")
        .def_prop_ro("l_tf", &BO::l_tf, "Screening length [Å], zero for a perfect metal.")
        .def_prop_ro("site_density", &BO::site_density, "Common site density [1/Å³], zero with per-site volumes.")
        .def_prop_ro("site_volume", &BO::site_volume, "Volume snapshot [Å³] in input order, empty with common density.")
        .def("set_field", &MdHandle::set_electrode_field, nb::arg("Ex"), nb::arg("Ey"), nb::arg("Ez"),
             "Set the uniform field for the charge solve before MD.set_observer (V/Å in metal units). "
             "For applied energy and forces also register MD.set_evaluator(atv.md.FixEfield(Ex, Ey, Ez)) once. "
             "The open-z slab requires Ex=Ey=0 and uses unwrapped z.")
        .def_prop_ro("Ex", &BO::Ex, "Charge-solve field along x [run electric field].")
        .def_prop_ro("Ey", &BO::Ey, "Charge-solve field along y [run electric field].")
        .def_prop_ro("Ez", &BO::Ez, "Charge-solve field along z [run electric field].")
        .def("set_xy_image_range", &BO::set_xy_image_range, nb::arg("range"),
             "Sum this many images on each side along x and y. Zero (default) uses the minimum image. "
             "Changing the range refreshes charges and forces at the start of the next run. "
             "The open-z Ewald slab accepts only zero and retains its own periodic sum.")
        .def_prop_ro("xy_image_range", &BO::xy_image_range, "Half-range of the explicit xy image sum in cells.")
        .def_prop_ro("last_matrix", &BO::last_matrix,
                     "Row-major slab elastance in ascending tag order, run "
                     "energy/charge².")
        .def_prop_ro("ion_potentials", &BO::ion_potentials,
                     "Site potentials b in tag order, in run energy/charge. Finite cells include the applied "
                     "potential -E·r. Open-z slabs exclude it.")
        .def_prop_ro("potential_offset", &BO::potential_offset,
                     "Mean site error under neutrality projection, zero otherwise, in run energy/charge. "
                     "The error is AQ + b - Psi in finite cells and AQ + b - Psi - Ez*z at unwrapped slab heights.")
        .def_prop_ro("constrained_residual", &BO::constrained_residual,
                     "Maximum absolute potential error after removing the shift, run energy/charge.")
        .def("add_electrode", nb::overload_cast<int, double>(&BO::add_electrode), nb::arg("type"), nb::arg("psi"),
             "Add a Frame atom type at potential psi [V].")
        .def("add_electrode", nb::overload_cast<int, double, double>(&BO::add_electrode), nb::arg("type"),
             nb::arg("psi"), nb::arg("eta"), "Add a type at psi [V] with its own width [1/Å].")
        .def("add_electrode_charge", &BO::add_electrode_charge, nb::arg("type"), nb::arg("q_total"),
             "Set a finite total charge [e] for this type. "
             "Any fixed charge takes precedence over neutrality projection.")
        .def("electrode_potential", &BO::electrode_potential, nb::arg("group"),
             "Potential [V] by zero-based registration order. A fixed-charge "
             "group reads zero until the first solve, then its floating "
             "potential.")
        .def_prop_ro("delta_psi", &BO::delta_psi, "Last registered potential minus the first [V].")
        .def_prop_ro("solve_residual", &BO::solve_residual,
                     "Maximum absolute site potential error including the applied field and common shift, "
                     "run energy/charge.")
        .def(
            "set_neutrality",
            [](BO& bo, const std::string& mode) {
                for (const auto& [name, value] : kNeutralityNames)
                {
                    if (mode == name)
                    {
                        bo.set_neutrality(value);
                        return;
                    }
                }
                throw std::invalid_argument("ConstPotBO: neutrality must be 'none', 'electrodes' or 'system', got '" +
                                            mode + "'");
            },
            nb::arg("mode"),
            "Choose which charge sum is held at zero: 'electrodes' (default), 'system' "
            "(electrodes and electrolyte) or 'none'.")
        .def_prop_ro("neutrality",
                     [](const BO& bo) {
                         for (const auto& [name, value] : kNeutralityNames)
                         {
                             if (bo.neutrality() == value)
                                 return std::string(name);
                         }
                         throw std::logic_error("ConstPotBO: unnamed neutrality mode");
                     })
        .def("total_charge", &BO::total_charge, nb::arg("group"), "Charge [e] by zero-based registration order.")
        .def_prop_ro("neutrality_residual", &BO::neutrality_residual,
                     "Absolute electrode charge sum (including ions for slabs) [e].")
        .def_prop_ro("matrix_condition", &BO::matrix_condition, "Diagonal ratio, ignoring mutual coupling.")
        .def_prop_ro("capacitance", &BO::capacitance, "Integral capacitance [e/V].");

    using Corr = cpu::ChargeChargeAutocorr;
    nb::class_<Corr, cpu::Component>(m, "ChargeChargeAutocorr",
                                     "Group-zero charge covariance over the last max_lag + 1 samples, every "
                                     "MD steps from index zero.")
        .def(nb::init<BO*, int, int>(), nb::arg("solver"), nb::arg("every") = 1, nb::arg("max_lag") = 50,
             nb::keep_alive<1, 2>())
        .def_prop_ro("n_samples", &Corr::n_samples, "Retained sample count.")
        .def_prop_ro("C0", &Corr::C0, "Population variance [e²].")
        .def("C_lag", &Corr::C_lag, nb::arg("lag"), "Covariance [e²] at lag in samples, zero if unavailable.");

    const auto require_distinct_types = [](const std::vector<int>& types, const char* reader) {
        if (std::set<int>(types.begin(), types.end()).size() != types.size())
            throw std::invalid_argument(std::string(reader) + " requires distinct electrode types");
    };
    using Charge = cpu::ElectrodeChargeObserver;
    nb::class_<Charge, cpu::Component>(m, "ElectrodeChargeObserver",
                                       "Sum atoms.charge at each step end for distinct atoms.type_id "
                                       "values in request order. Getters use the driver's run units. Frame "
                                       "metadata uses the Frame's source units. Missing types contribute "
                                       "zero. No solver required.")
        .def(
            "__init__",
            [require_distinct_types](Charge* self, std::vector<int> types, BigInt every) {
                require_distinct_types(types, "ElectrodeChargeObserver");
                new (self) Charge(std::move(types), every);
            },
            nb::arg("electrode_types"), nb::arg("capture_every") = 0)
        .def_prop_ro("sample_steps", &Charge::sample_steps, "Snapshot of zero-based sampled MD steps.")
        .def_prop_ro("sample_charges", &python::electrode_samples<Charge>,
                     "Charge snapshots in run units, indexed by sample then electrode.")
        .def_prop_ro("n_electrodes", &Charge::n_electrodes, "Number of requested types.")
        .def_prop_ro("total_charges", &Charge::total_charges,
                     "Snapshot of the latest totals in request order, in the "
                     "driver's run units.")
        .def("electrode_type", &Charge::electrode_type, nb::arg("e"), "Atom type at zero-based electrode index e.")
        .def("total_charge", &Charge::total_charge, nb::arg("e"),
             "Latest total in the driver's run units at zero-based "
             "electrode index e.");

    using Cap = cpu::CapacitanceChargeFluctuation;
    nb::class_<Cap, cpu::Component>(m, "CapacitanceChargeFluctuation",
                                    "Sample atoms.charge by distinct atoms.type_id at step end. Only "
                                    "the first requested type contributes to the running moments. "
                                    "No charge solver required. Units below assume metal units.")
        .def(
            "__init__",
            [require_distinct_types](Cap* self, std::vector<int> types, double temperature, double delta) {
                require_distinct_types(types, "CapacitanceChargeFluctuation");
                new (self) Cap(std::move(types), temperature, delta);
            },
            nb::arg("electrode_types"), nb::arg("temperature_K"), nb::arg("delta_psi_V") = 0.0)
        .def_prop_ro("n_samples", &Cap::n_samples, "Completed steps since reset.")
        .def_prop_ro("temperature", &Cap::temperature, "Temperature [K].")
        .def_prop_ro("delta_psi", &Cap::delta_psi, "Applied potential difference [V].")
        .def_prop_ro("n_electrodes", &Cap::n_electrodes, "Number of requested types.")
        .def_prop_ro("mean_charge", &Cap::mean_charge, "Mean primary charge [e].")
        .def_prop_ro("charge_variance", &Cap::charge_variance, "Population variance of primary charge [e²].")
        .def_prop_ro("differential_capacitance", &Cap::differential_capacitance,
                     "Charge variance divided by k_B T [e/V].")
        .def_prop_ro("integral_capacitance", &Cap::integral_capacitance,
                     "Mean charge divided by delta_psi [e/V]. NaN before "
                     "sampling or at zero voltage.")
        .def("electrode_type", &Cap::electrode_type, nb::arg("index"), "Type at a zero-based index in request order.")
        .def("total_charge", &Cap::total_charge, nb::arg("index"),
             "Latest total [e] at a zero-based index in request order.")
        .def("reset", &Cap::reset, "Clear samples and totals, keeping the parameters.");

    using Elastance = cpu::ElastanceObserver;
    nb::class_<Elastance, cpu::Component>(m, "ElastanceObserver",
                                          "End-of-step diagnostics of the registered constant-potential solver.")
        .def(nb::init<BO*>(), nb::arg("solver"), nb::keep_alive<1, 2>())
        .def_prop_ro("last_condition", &Elastance::last_condition,
                     "Spectral condition of elastance, restricted to neutral "
                     "modes for slabs.")
        .def_prop_ro("last_capacitance", &Elastance::last_capacitance, "Last integral capacitance [e/V].");

    nb::class_<cpu::ConfigurationalTemperature, cpu::Component>(
        m, "ConfigurationalTemperature",
        "Observer of the first-order configurational temperature "
        "k_B T_C1 = N / D, N = sum_i |F_i|^2 of the interaction force (an "
        "applied FixEfield excluded), D = sum_i lap_i U (Petravic & "
        "Delhommelle eq. 7), evaluated at post_force every `every` steps. "
        "The run averages <N> and <D> give T_CONF = <N>/(k_B <D>) of eq. (5) "
        "(mean_temperature); each run() is a new run and starts a new "
        "average. Every force "
        "term must supply its curvature (PairBorn, CoulLong, KSpaceEwald). "
        "Under Ewald the Coulomb Laplacian is the background constant "
        "-4 pi k_e sum q^2 / V, which this observer includes. CPU only.")
        .def(nb::init<int>(), nb::arg("every") = 1, "Evaluate every `every` steps (>= 1).")
        .def_prop_ro(
            "temperature", [](const cpu::ConfigurationalTemperature& o) { return o.last().temperature; },
            "T_C1 [temperature] of the last evaluation.")
        .def_prop_ro(
            "force_sq", [](const cpu::ConfigurationalTemperature& o) { return o.last().force_sq; },
            "N = sum |F|^2 [force^2] of the last evaluation.")
        .def_prop_ro(
            "laplacian", [](const cpu::ConfigurationalTemperature& o) { return o.last().laplacian; },
            "D = sum lap U [energy/length^2] of the last evaluation.")
        .def_prop_ro(
            "samples", [](const cpu::ConfigurationalTemperature& o) { return o.samples(); },
            "Evaluations averaged since the last run() began.")
        .def_prop_ro(
            "mean_temperature", [](const cpu::ConfigurationalTemperature& o) { return o.mean().temperature; },
            "T_CONF = <N>/(k_B <D>) [temperature] over the last run() "
            "(eq. 5; not the mean of T_C1).")
        .def_prop_ro(
            "mean_force_sq", [](const cpu::ConfigurationalTemperature& o) { return o.mean().force_sq; },
            "<N> [force^2] over the last run().")
        .def_prop_ro(
            "mean_laplacian", [](const cpu::ConfigurationalTemperature& o) { return o.mean().laplacian; },
            "<D> [energy/length^2] over the last run().");

    nb::class_<cpu::task::ZeroMomentumParams>(m, "ZeroMomentum")
        .def(nb::init<int>(), nb::arg("every") = 1, "Remove net linear momentum every specified number of steps.");

    nb::class_<cpu::task::InitVelocityParams>(m, "InitVelocity", "Maxwell-Boltzmann velocity initialization.")
        .def(
            "__init__",
            [](cpu::task::InitVelocityParams* p, double temperature, unsigned seed) {
                new (p) cpu::task::InitVelocityParams{temperature, seed};
            },
            nb::arg("temperature"), nb::arg("seed"), "Construct with target temperature [temperature] and RNG seed.");

    nb::class_<cpu::task::NoseHooverParams>(m, "NoseHoover", "Nose-Hoover thermostat.")
        .def(
            "__init__",
            [](cpu::task::NoseHooverParams* p, double T_target, double tau_T, double dt) {
                new (p) cpu::task::NoseHooverParams{T_target, tau_T, dt};
            },
            nb::arg("T_target"), nb::arg("tau_T"), nb::arg("dt"),
            "Construct with target temperature [temperature], coupling time "
            "tau_T [time], and timestep [time].");

    nb::class_<cpu::task::FixLangevinParams>(m, "Langevin",
                                             "Langevin thermostat. Setup uses the current temperature target. Each "
                                             "Verlet or outer rRESPA step uses the target at its end. Set "
                                             "MD.set_run_span before splitting a ramp across runs.")
        .def(
            "__init__",
            [](cpu::task::FixLangevinParams* p, double T_start, std::optional<double> T_stop, double damp, double dt,
               unsigned seed) { new (p) cpu::task::FixLangevinParams{T_start, ramp_end_wire(T_stop), damp, dt, seed}; },
            nb::arg("T_start"), nb::arg("T_stop").none(), nb::arg("damp"), nb::arg("dt"), nb::arg("seed"),
            "Construct with ramp temperatures T_start/T_stop [temperature] "
            "(T_stop=None keeps T_start), "
            "damping time damp [time], timestep dt [time], and RNG seed. On "
            "CPU and CUDA, the random force uses the integrator's published "
            "timestep (full VelocityVerlet step or outer rRESPA step). dt "
            "applies only if no timestep is published.");

    nb::class_<cpu::md::Berendsen>(
        m, "Berendsen",
        "Weakly couple all velocities to a fixed or ramped target after each completed step. "
        "Positive tau and dt use run time units. Temperatures use run temperature units. "
        "Heat removed accumulates in thermostat_energy. This bath suppresses kinetic fluctuations.")
        .def(nb::init<double, double, double, std::optional<double>>(), nb::arg("T_start"), nb::arg("tau"),
             nb::arg("dt"), nb::arg("T_stop") = nb::none())
        .def_prop_ro("T_start", &cpu::md::Berendsen::T_start)
        .def_prop_ro("T_stop", &cpu::md::Berendsen::T_stop)
        .def_prop_ro("tau", &cpu::md::Berendsen::tau)
        .def_prop_ro("dt", &cpu::md::Berendsen::dt);

    nb::class_<cpu::md::TempRescale>(
        m, "TempRescale",
        "Rescale all velocities every N completed steps outside an inclusive temperature window. "
        "Use MD(device='cpu') and set MD.set_run_span before splitting a ramp. Heat removed accumulates in "
        "thermostat_energy. At setup and after each step, conserved includes potential, kinetic and bath energy.")
        .def(nb::init<BigInt, double, double, double, double>(), nb::arg("every"), nb::arg("T_start"),
             nb::arg("T_stop"), nb::arg("window"), nb::arg("fraction"),
             "Targets and window use run temperature units. The positive fraction is dimensionless.")
        .def_prop_ro("every", &cpu::md::TempRescale::every)
        .def_prop_ro("T_start", &cpu::md::TempRescale::T_start)
        .def_prop_ro("T_stop", &cpu::md::TempRescale::T_stop)
        .def_prop_ro("window", &cpu::md::TempRescale::window)
        .def_prop_ro("fraction", &cpu::md::TempRescale::fraction);

    nb::class_<cpu::task::FixCsvrParams>(m, "CSVR", "Bussi canonical-sampling velocity-rescale thermostat.")
        .def(
            "__init__",
            [](cpu::task::FixCsvrParams* p, double T_start, double tau, double dt, unsigned seed,
               std::vector<int> types, const std::string& bias) {
                std::uint8_t b = 0;
                if (bias == "com")
                {
                    b = static_cast<std::uint8_t>(ATV::md::TemperatureBias::Com);
                }
                else if (bias != "none")
                {
                    throw std::invalid_argument("CSVR: bias must be 'none' or 'com', got '" + bias + "'");
                }
                for (int t : types)
                {
                    if (t < 0)
                        throw std::invalid_argument("CSVR: atom types must be >= 0, got " + std::to_string(t));
                }
                new (p) cpu::task::FixCsvrParams{T_start, tau, dt, seed, std::move(types), b};
            },
            nb::arg("T_start"), nb::arg("tau"), nb::arg("dt"), nb::arg("seed"), nb::arg("types") = std::vector<int>{},
            nb::arg("bias") = "none",
            "Construct with target temperature [temperature], coupling time "
            "tau [time], timestep dt [time] and RNG seed. `types` restricts "
            "the thermostat to atoms whose force-field type (molpy "
            "atoms.type_id) is listed (empty: every atom); bias='com' "
            "measures and rescales velocities relative to the group's "
            "centre-of-mass velocity. Several CSVR thermostats may be set on "
            "one driver, each with its own group and seed.")
        .def_ro("types", &cpu::task::FixCsvrParams::types)
        .def_prop_ro("bias",
                     [](const cpu::task::FixCsvrParams& p) { return std::string(p.bias == 0 ? "none" : "com"); });

    nb::class_<cpu::task::NoseHooverNhParams>(m, "NoseHooverNH",
                                              "Nose-Hoover chains with a barostat: NPT (tau_T > 0) or NPH (tau_T = "
                                              "0, no atom thermostat).\n\n"
                                              "With tau_T = 0 the barostat and its chain still run; their masses use "
                                              "the reference temperature T_target when positive, otherwise the "
                                              "temperature at the first run, and T_stop must stay unset.\n\n"
                                              "NPT is the constant particle-number / pressure / temperature "
                                              "ensemble: the cell volume is a dynamical variable driven towards "
                                              "P_target while a Nose-Hoover chain (a chain of thermostat variables, "
                                              "each thermostatting the previous one) holds the temperature at "
                                              "T_target. One Trotter-split step therefore does the work of "
                                              "integrator + thermostat + barostat, so this REPLACES the time "
                                              "integrator: install it via set_integrator, never alongside "
                                              "VelocityVerlet, NoseHoover or BerendsenBarostat.\n\n"
                                              "The lockstep-xy and constant-surface-tension knobs of the C++ class "
                                              "(`set_couple_xy`, `set_surface_tension`) are not bound; they stay at "
                                              "their defaults here.")
        .def(
            "__init__",
            [](cpu::task::NoseHooverNhParams* p, double T_target, double tau_T, double P_target, double tau_P,
               double dt, double drag, int mtchain, int mpchain, std::array<bool, 3> couple_axis,
               std::optional<double> T_stop) {
                new (p) cpu::task::NoseHooverNhParams{T_target, tau_T,   P_target, tau_P,       dt,
                                                      drag,     mtchain, mpchain,  couple_axis, ramp_end_wire(T_stop)};
            },
            nb::arg("T_target"), nb::arg("tau_T"), nb::arg("P_target"), nb::arg("tau_P"), nb::arg("dt"),
            nb::arg("drag") = static_cast<double>(0), nb::arg("mtchain") = 3, nb::arg("mpchain") = 3,
            nb::arg("couple_axis") = std::array<bool, 3>{true, true, true}, nb::arg("T_stop") = nb::none(),
            "Construct with target temperature T_target [temperature], "
            "thermostat coupling time tau_T [time] (0 for NPH), target "
            "pressure P_target [pressure] (positive compressive; in the run's "
            "pressure unit: metal bar, real atm), barostat coupling time tau_P "
            "[time] (0 for NVT, P_target is then unused), and timestep dt "
            "[time]. A coupling time is the timescale on which that setpoint "
            "is enforced; both are usually tens (tau_T) to hundreds (tau_P) of "
            "timesteps.\n\n"
            "Optional knobs, all defaulted to the C++ values:\n"
            "  drag        extra empirical damping of the Nose-Hoover chain "
            "momenta; dimensionless, 0 disables.\n"
            "  mtchain     atom thermostat chain length (default 3).\n"
            "  mpchain     barostat thermostat chain length (default 3).\n"
            "  couple_axis per-axis barostat enable {x, y, z}; a False axis is "
            "frozen (its cell edge never rescales, so that direction stays "
            "NVT).\n"
            "  T_stop      end temperature [temperature] of a linear setpoint "
            "ramp across the run span, >= 0. None (default) holds the setpoint "
            "at T_target. The run span is MD.set_run_span's window, else the "
            "first run()'s [0, n_steps]; continued run() calls continue it.")
        .def_ro("tau_T", &cpu::task::NoseHooverNhParams::tau_T, "Atom-thermostat damping [time]; 0 is NPH.")
        .def_ro("tau_P", &cpu::task::NoseHooverNhParams::tau_P, "Barostat damping [time]; 0 is NVT.");

    nb::class_<cpu::task::ParrinelloRahmanNptParams>(
        m, "ParrinelloRahmanNPT",
        "Martyna-Tobias-Klein NPT integrator with full cell-matrix degrees "
        "of freedom (Parrinello-Rahman dynamics).\n\n"
        "Same NPT ensemble as NoseHooverNH, but the cell is driven by a "
        "symmetric strain-rate tensor with six independent components "
        "(xx, yy, zz, xy, xz, yz) instead of three diagonal ones: the tilt "
        "factors evolve, so the cell can shear and not just breathe. That "
        "is what you want for a solid under a structural transition; for a "
        "liquid or an isotropic solid the diagonal NoseHooverNH is "
        "cheaper and equivalent on average. It likewise REPLACES the time "
        "integrator — install via set_integrator, not alongside "
        "VelocityVerlet.\n\n"
        "The C++ class also exposes a barostat-mass override and chain-"
        "length setters (`W_cell`, `set_drag`, `set_chains`); "
        "those are not bound and stay at their defaults.")
        .def(
            "__init__",
            [](cpu::task::ParrinelloRahmanNptParams* p, double T_target, double P_target, double tau_T, double tau_P,
               double dt) { new (p) cpu::task::ParrinelloRahmanNptParams{T_target, P_target, tau_T, tau_P, dt}; },
            nb::arg("T_target"), nb::arg("P_target"), nb::arg("tau_T"), nb::arg("tau_P"), nb::arg("dt"),
            "Construct with target temperature T_target [temperature], target "
            "hydrostatic pressure P_target [pressure] (positive compressive; "
            "metal bar, real atm), thermostat coupling time tau_T [time], "
            "barostat coupling time tau_P [time], and timestep dt [time].\n\n"
            "Mind the order: it is (T_target, P_target, tau_T, tau_P, dt) — "
            "both setpoints first, then both coupling times — whereas "
            "NoseHooverNH pairs each setpoint with its own coupling time "
            "(T_target, tau_T, P_target, tau_P, dt). Passing NoseHooverNH's "
            "order here silently swaps P_target with tau_T.");

    nb::class_<cpu::task::BerendsenBarostatParams>(
        m, "BerendsenBarostat",
        "Berendsen isotropic barostat.\n\n"
        "After the final kick, pressure uses the kinetic tensor and virial at "
        "the old volume. The volume ratio is limited to [0.5, 2]. Remapping "
        "leaves velocities and forces unchanged. It scales the box edges and "
        "every atom position about the origin by one common factor, nudging "
        "the pressure towards P_target. Being a plain relaxation it is robust "
        "and cheap, but it does NOT sample a rigorous NPT distribution — use "
        "it to equilibrate a box, and NoseHooverNH (or ParrinelloRahmanNPT) to "
        "produce production NPT statistics.\n\n"
        "Install it using set_barostat with VelocityVerlet and an optional "
        "thermostat.")
        .def(
            "__init__",
            [](cpu::task::BerendsenBarostatParams* p, double P_target, double tau_P, double dt, double bulk_modulus) {
                new (p) cpu::task::BerendsenBarostatParams{P_target, tau_P, dt, bulk_modulus};
            },
            nb::arg("P_target"), nb::arg("tau_P"), nb::arg("dt"), nb::arg("bulk_modulus") = static_cast<double>(10),
            "Construct with target pressure P_target [pressure] (positive "
            "compressive; metal bar, real atm), barostat coupling time tau_P "
            "[time], and timestep dt [time].\n\n"
            "bulk_modulus is the tunable modulus beta [pressure]. It divides "
            "the per-step rescale, so a larger value means a gentler box "
            "change and slower pressure relaxation. The default is 10.0 in "
            "the run's pressure unit.");

    nb::class_<cpu::task::ThermoParams>(m, "Thermo",
                                        "Thermodynamic output at end_of_step.\n\n"
                                        "The `step` column is the number of completed MD steps and the line "
                                        "is the state after that many steps. Each run() first prints the "
                                        "header and the initial state (step 0), then the state after every "
                                        "`freq`-th step and after the last step: run(frame, 1000) at freq=100 "
                                        "prints steps 0, 100, ..., 1000. freq=0 prints the first and last "
                                        "step of each run only.")
        .def(
            "__init__", [](cpu::task::ThermoParams* p, int freq) { new (p) cpu::task::ThermoParams{freq}; },
            nb::arg("freq"), "Construct with output frequency (every N steps).");

    // Unconditional: the wheel forces ATV_BUILD_IO=ON through the CMake
    // module DAG (ATV_BUILD_PYTHON -> ATV_BUILD_IO), so the trajectory
    // writer is present on every extension and needs no capability probe.
    nb::class_<cpu::task::XyzRecorderParams>(m, "XYZ",
                                             "XYZ trajectory output at end_of_step.\n\n"
                                             "Writes one frame — element symbol plus x y z [length] per atom, under "
                                             "a comment line carrying the cell and the typed frame metadata — every "
                                             "`freq` steps. The symbol is derived from the frame's per-atom "
                                             "`atomic_number` column (Z), so Z=18 is written as Ar.\n\n"
                                             "The first write of a given recorder truncates the file and every "
                                             "later write of that same recorder appends, so handing a NEW XYZ(path, "
                                             "freq) to a second run starts the trajectory over instead of extending "
                                             "it.\n\n"
                                             "A frame's step is the number of completed MD steps and the frame is "
                                             "the state after exactly that many steps. A run() writes the initial "
                                             "state (step 0) and then the state after every `freq`-th step, up to "
                                             "and including the last: a 10-step run at freq=5 writes 3 frames "
                                             "(steps 0, 5 and 10). Each run() call advances a freshly materialized "
                                             "working frame, so chunked run() calls are not one continued "
                                             "trajectory — do not rely on the step index carrying over between "
                                             "them.")
        .def(
            "__init__",
            [](cpu::task::XyzRecorderParams* p, std::string filename, int freq) {
                new (p) cpu::task::XyzRecorderParams{std::move(filename), freq};
            },
            nb::arg("filename"), nb::arg("freq") = 1,
            "Construct with the output path and the write cadence.\n\n"
            "  filename  output XYZ path (truncated on the first write, "
            "appended to afterwards).\n"
            "  freq      write cadence [steps, >= 1; default 1] — one frame "
            "whenever the completed-step count is a multiple of freq "
            "(including the initial state, step 0).\n\n"
            "This object is a plain parameter record; the values are checked "
            "when the recorder is built, so an empty path or freq < 1 raises "
            "ValueError from MD.set_record(...), not from here.");

#ifdef ATV_HAS_IO
    // Bound once here as the task-wire mirror: the CPU handle mirrors it to
    // the MPI launcher, and the CUDA MD handle (bind_cuda.cu) accepts the
    // same record and builds cuda::MrecRecorder from it.
    nb::class_<cpu::task::MrecRecorderParams>(m, "MrecRecorder",
                                              "molrec (`*.mrec`) trajectory output at end_of_step, on the CPU and "
                                              "the CUDA MD driver alike, and under the MPI launcher.\n\n"
                                              "Every `every` steps one frame is appended to the store, every value "
                                              "in the run's units and never converted (real: A, A/fs, kcal/mol/A, "
                                              "kcal/mol; metal: A, A/ps, eV/A, eV): positions [length], velocities "
                                              "[velocity], forces [force], charges [charge], images (int32 ix/iy/iz, "
                                              "so unwrapped = x + ix*a + iy*b + iz*c), tags, mass [mass], the "
                                              "identity columns the frame carries (force-field type as `type_id`, "
                                              "species as `atomic_number`; an absent one stays absent), the cell, "
                                              "the energies/virial in the frame metadata, the step and — with an "
                                              "integrator — elapsed time [time]. The step is the number of "
                                              "completed MD steps and the frame is the state after exactly that many "
                                              "steps: a run() of n steps at every=k records steps 0, k, 2k, ..., up "
                                              "to and including n. Rows are in ascending tag order. Read it back "
                                              "with `molpy.io.mrec.MrecReader(path)`; the store's `status` section "
                                              "records `state` (with the `error` when the run failed), "
                                              "`frames_written` and, on CUDA, the `buffer` accounting of the "
                                              "driver's capture buffer (`budget_bytes`, `frame_bytes`, `peak_bytes`, "
                                              "`blocked_episodes`, `blocked_seconds`).\n\n"
                                              "The first frame replaces any store at the path. Continued run() calls "
                                              "on the same frame extend the same trajectory on both devices, the "
                                              "step axis continuing and the boundary step written once. Under the "
                                              "MPI launcher every rank gathers its atoms to rank 0, which alone "
                                              "writes.\n\n"
                                              "CUDA recording is asynchronous but lossless: frames travel through "
                                              "the driver's one shared capture buffer (MD(capture_buffer_bytes=…)) "
                                              "and when it is full the run waits until the consumers free space — "
                                              "no frame is ever dropped. Waits are logged and recorded in the "
                                              "`status` section. If writing fails (disk full, I/O error) the run "
                                              "stops with RuntimeError naming the store and the cause, and the "
                                              "status records state = \"failed\".")
        .def(
            "__init__",
            [](cpu::task::MrecRecorderParams* p, std::string path, int every, std::uint64_t flush_every, bool durable) {
                new (p) cpu::task::MrecRecorderParams{std::move(path), every, flush_every, durable};
            },
            nb::arg("path"), nb::arg("every") = 1, nb::arg("flush_every") = 0, nb::arg("durable") = true,
            "  path         output store, must end in .mrec\n"
            "  every        write cadence [steps, >= 1; default 1] — one "
            "frame whenever the completed-step count is a multiple of every "
            "(including the initial state, step 0)\n"
            "  flush_every  automatic commit cadence [frames]; 0 lets molpy "
            "commit whole chunks\n"
            "  durable      sync the files on each commit\n\n"
            "The frame buffer is the driver's, not the recorder's: "
            "MD(capture_buffer_bytes=…). Checked by MD.set_record (ValueError "
            "on a bad path or every < 1).")
        .def_ro("path", &cpu::task::MrecRecorderParams::path)
        .def_ro("every", &cpu::task::MrecRecorderParams::every)
        .def_ro("flush_every", &cpu::task::MrecRecorderParams::flush_every)
        .def_ro("durable", &cpu::task::MrecRecorderParams::durable);
#endif

    // ── MD driver (categorical setters) ──
    nb::class_<MdHandle> md(m, "MD",
                            "Molecular dynamics driver (CPU backend).\n\n"
                            "Configure it fully before the first run(): the execution plan is "
                            "compiled exactly once, so every setter — and on(phase) — raises "
                            "RuntimeError afterwards. A different configuration means a new MD "
                            "object. Running again with the same configuration stays legal.");
    ATV::python::bind_units(
        md, [](MdHandle& h) -> cpu::md::MD& { return h.driver(); },
        [](const MdHandle& h, const char* s) { h.require_configurable_(s); });
#ifdef ATV_HAS_ANALYSIS
    // Domain discovery must not depend on any particular observer being registered.
    m.attr("_trajectory_analysis") = true;
    nb::class_<RDF>(m, "RDF", "Stream g(r) to r_max [run length]. freq is in steps (0 means every step).")
        .def(nb::init<double, int, int>(), nb::arg("r_max"), nb::arg("n_bins"), nb::arg("freq") = 0)
        .def_prop_ro("freq", &RDF::frequency)
        .def_prop_ro("n_samples", &RDF::n_samples, "Frames accumulated through the last run.")
        .def_prop_ro("bin_centers", &RDF::bin_centers, "Bin centers [run length] after MD.shutdown().")
        .def_prop_ro("gr", &RDF::gr, "Normalized pair distribution [dimensionless] after MD.shutdown().");
    nb::class_<MSD>(m, "MSD", "All-origins MSD. dt is the time between captures in run units.")
        .def(nb::init<double, int, int>(), nb::arg("dt"), nb::arg("freq") = 0, nb::arg("window") = 256)
        .def_prop_ro("freq", &MSD::frequency)
        .def_prop_ro("n_frames", &MSD::n_frames, "Frames accumulated through the last run.")
        .def_prop_ro("lag_times", &MSD::lag_times, "Lags [run time] after MD.shutdown().")
        .def_prop_ro("curve", &MSD::curve, "Mean squared displacement [length squared] after MD.shutdown().")
        .def_prop_ro("diffusion", &MSD::diffusion, "Einstein fit [length squared / time] after MD.shutdown().");
    nb::class_<VACF>(m, "VACF", "Mean-subtracted VACF. dt is the time between captures in run units.")
        .def(nb::init<double, int, int>(), nb::arg("dt"), nb::arg("resolution") = 256, nb::arg("freq") = 0)
        .def_prop_ro("freq", &VACF::frequency)
        .def_prop_ro("n_frames", &VACF::n_frames, "Frames accumulated through the last run.")
        .def_prop_ro("lag_times", &VACF::lag_times, "Lags [run time] after MD.shutdown().")
        .def_prop_ro("curve", &VACF::curve,
                     "Covariance per velocity component [velocity squared] after MD.shutdown().");
    md.def("set_observer", &MdHandle::set_local_observer_<RDF>, nb::arg("comp"), nb::keep_alive<1, 2>())
        .def("set_observer", &MdHandle::set_local_observer_<MSD>, nb::arg("comp"), nb::keep_alive<1, 2>())
        .def("set_observer", &MdHandle::set_local_observer_<VACF>, nb::arg("comp"), nb::keep_alive<1, 2>());
#endif
    md.def("shutdown", &MdHandle::shutdown, "End this trajectory and finalize its observers.");
    using Move = cpu::md::FixMove;
    nb::class_<Move>(m, "FixMove",
                     "Prescribe one type's motion with MD.set_observer. The integrator supplies dt. "
                     "FixMove clears forces on that type during post_force, retaining interaction energy and virial. "
                     "Use VelocityVerlet with one motion per type and no later force writers. "
                     "Reuse the same driver and Frame to continue from the original unwrapped positions.")
        .def(nb::init<double, double, double, int, std::optional<double>>(), nb::arg("vx"), nb::arg("vy"),
             nb::arg("vz"), nb::arg("type_id"), nb::arg("dt") = nb::none(),
             "Translate at constant velocity [length/time].")
        .def(nb::init<std::array<double, 3>, std::array<double, 3>, double, int, double>(), nb::arg("point"),
             nb::arg("axis"), nb::arg("period"), nb::arg("type_id"), nb::arg("dt"),
             "Rotate right-handed around the line through point [length] along axis, once per period [time].")
        .def_prop_ro("vx", &Move::vx)
        .def_prop_ro("vy", &Move::vy)
        .def_prop_ro("vz", &Move::vz)
        .def_prop_ro("point", &Move::point)
        .def_prop_ro("axis", &Move::axis, "Normalized rotation axis.")
        .def_prop_ro("period", &Move::period)
        .def_prop_ro("device", [](const Move&) { return "cpu"; })
        .def_prop_ro("type_id", &Move::type_id)
        .def_prop_ro("timestep", &Move::timestep)
        .def_prop_ro("last_z", &Move::last_z, "First selected atom's unwrapped z after drift [length].");
    md.def("set_observer", &MdHandle::set_local_observer_<Move>, nb::arg("comp"), nb::keep_alive<1, 2>());

    using Recenter = cpu::md::FixRecenter;
    nb::class_<Recenter>(m, "FixRecenter",
                         "Translate positions after drift in local Verlet. Each target is a run length, "
                         "'INIT' (initial unwrapped center of mass) or None (no shift). Positive masks "
                         "select atoms sharing any bit in atoms.group_mask. Measure all atoms by default "
                         "and move the measured group unless shift_mask is given.")
        .def(
            "__init__",
            [](Recenter* self, const std::array<nb::object, 3>& target, std::optional<int> group_mask,
               std::optional<int> shift_mask) { new (self) Recenter(recenter_target(target), group_mask, shift_mask); },
            nb::arg("target"), nb::arg("group_mask") = nb::none(), nb::arg("shift_mask") = nb::none())
        .def_prop_ro("target", &recenter_axes, "Requested x, y, z targets as run lengths, 'INIT' or None.")
        .def_prop_ro("group_mask", &Recenter::group_mask, "Measured group bits, or None for all atoms.")
        .def_prop_ro("shift_mask", &Recenter::shift_mask,
                     "Translated group bits, or None if omitted or equal to group_mask.")
        .def_prop_ro("com", &Recenter::com, "Latest unwrapped center before translation in run length units.")
        .def_prop_ro("shift", &Recenter::shift, "Latest translation in run length units.")
        .def_prop_ro("distance", &Recenter::distance, "Euclidean length of the translation in run units.");
    md.def("set_observer", &MdHandle::set_local_observer_<Recenter>, nb::arg("comp"), nb::keep_alive<1, 2>());
    using Reflect = cpu::md::FixWallReflect;
    nb::class_<Reflect>(m, "FixWallReflect",
                        "Reflect owned atoms after drift on a nonperiodic axis (0/1/2). "
                        "Use side -1 low or +1 high and wall_pos in run length units. "
                        "For slab electrostatics use Ewald2D with periodic x and y. "
                        "Fully periodic reciprocal solvers cannot use reflecting walls.")
        .def(nb::init<int, int, double>(), nb::arg("axis"), nb::arg("side"), nb::arg("wall_pos"));
    md.def("set_observer", &MdHandle::set_local_observer_<Reflect>, nb::arg("comp"), nb::keep_alive<1, 2>());
    using AddForce = cpu::md::FixAddForce;
    nb::class_<AddForce, cpu::Component>(
        m, "FixAddForce",
        "Add a constant force in run units to atoms of type_id in Evaluate or MD. "
        "With R = r + H image, the bias is -sum(F dot R) and delivered work is U(0) - U(t). "
        "virial=True adds the summed outer product F ⊗ R in xx, yy, zz, xy, xz, yz order "
        "to stress in run energy units.")
        .def(nb::init<double, double, double, int, bool>(), nb::arg("Fx"), nb::arg("Fy"), nb::arg("Fz"),
             nb::arg("type_id"), nb::arg("virial") = false)
        .def("set_force", &AddForce::set_force, nb::arg("Fx"), nb::arg("Fy"), nb::arg("Fz"),
             "Replace the three components in run force units.")
        .def_prop_ro("Fx", &AddForce::Fx)
        .def_prop_ro("Fy", &AddForce::Fy)
        .def_prop_ro("Fz", &AddForce::Fz)
        .def_prop_ro("type_id", &AddForce::type_id)
        .def_prop_ro("virial", &AddForce::virial)
        .def_prop_ro("last_energy", &AddForce::last_energy, "Latest bias contribution in run energy units.");
    md.def("set_evaluator", &MdHandle::set_wall<AddForce>, nb::arg("pull"), nb::keep_alive<1, 2>());
    using Ave = cpu::md::FixAveForce;
    nb::class_<Ave>(m, "FixAveForce",
                    "Single-rank Verlet group mean plus constant offsets in "
                    "run force units. None preserves an axis. Omit type_id "
                    "to select all atoms.")
        .def(nb::init<std::optional<double>, std::optional<double>, std::optional<double>, std::optional<int>>(),
             nb::arg("fx").none(), nb::arg("fy").none(), nb::arg("fz").none(), nb::arg("type_id") = nb::none())
        .def_prop_ro("last_original_force", &Ave::last_original_force,
                     "XYZ group force sums before the latest replacement.")
        .def_prop_ro("device", [](const Ave&) { return "cpu"; });
#ifdef ATV_HAS_PATH
    md.def("set_evaluator", &MdHandle::set_wall<cpu::bias::ABF>, nb::arg("bias"), nb::keep_alive<1, 2>());
#endif
    md.def("set_evaluator", &MdHandle::set_wall<Ave>, nb::arg("aveforce"), nb::keep_alive<1, 2>());
    auto bind_projection = [&]<typename Fix>(const char* name, const char* doc) {
        nb::class_<Fix>(m, name, doc)
            .def(nb::init<double, double, double, std::optional<int>>(), nb::arg("dx"), nb::arg("dy"), nb::arg("dz"),
                 nb::arg("type_id") = nb::none())
            .def_prop_ro("device", [](const Fix&) { return "cpu"; });
        md.def("set_evaluator", &MdHandle::set_wall<Fix>, nb::arg("projection"), nb::keep_alive<1, 2>());
    };
    bind_projection.operator()<cpu::md::FixLineForce>(
        "FixLineForce", "Keep force parallel to finite nonzero (dx, dy, dz) from the first "
                        "kick. Optional positive type_id selects current rows. Dimensionless "
                        "direction. Velocities are never projected.");
    bind_projection.operator()<cpu::md::FixPlaneForce>(
        "FixPlaneForce", "Remove force parallel to finite nonzero (dx, dy, dz) from the first "
                         "kick. Optional positive type_id selects current rows. Dimensionless "
                         "normal. Velocities are never projected.");
    using SetForce = cpu::md::FixSetForce;
    using Axis = std::optional<double>;
    nb::class_<SetForce>(m, "FixSetForce",
                         "Replace finite force components in run units from the first Verlet "
                         "kick. None preserves an axis. Optional positive type_id selects "
                         "current rows. original_force sums all incoming components.")
        .def(nb::init<Axis, Axis, Axis, std::optional<int>>(), nb::arg("fx"), nb::arg("fy"), nb::arg("fz"),
             nb::arg("type_id") = nb::none())
        .def_prop_ro("device", [](const SetForce&) { return "cpu"; })
        .def_prop_ro("original_force", &SetForce::original_force);
    md.def("set_evaluator", &MdHandle::set_wall<SetForce>, nb::arg("fix"), nb::keep_alive<1, 2>());
    using Viscous = cpu::md::FixViscous;
    nb::class_<Viscous>(m, "FixViscous",
                        "Add -gamma * velocity to each owned force. Gamma has units of "
                        "force per velocity. Optional scales map positive type_id values "
                        "to dimensionless factors. Supply vx, vy and vz, including zeros.")
        .def(nb::init<double, const std::map<int, double>&>(), nb::arg("gamma"), nb::arg("scales") = nb::dict())
        .def_prop_ro("device", [](const Viscous&) { return "cpu"; });
    md.def("set_evaluator", &MdHandle::set_wall<Viscous>, nb::arg("viscous"), nb::keep_alive<1, 2>());
    using Pull = cpu::md::FixSmdCvel;
    nb::class_<Pull>(m, "FixSMD",
                     "Steer the unwrapped center of mass in Verlet with mode='cvel'. "
                     "Use group_mask to match any shared bit in atoms.group_mask, "
                     "type_id for one type, or neither for all atoms. K is "
                     "energy/length², velocity is signed length/time and anchor "
                     "and r0 are lengths. None excludes an axis. Setup advances "
                     "the target once. Continued runs preserve accumulated work. "
                     "For two disjoint groups replace anchor with couple_mask and direction. "
                     "Each component is an initial length, 'auto' to follow the separation, "
                     "or None to disable. Coupling adds spring energy without a virial.")
        .def(nb::init<double, double, std::array<std::optional<double>, 3>, double, std::optional<int>,
                      std::optional<int>, const std::string&>(),
             nb::arg("K"), nb::arg("velocity"), nb::arg("anchor"), nb::arg("r0") = 0., nb::arg("type_id") = nb::none(),
             nb::arg("group_mask") = nb::none(), nb::arg("mode") = "cvel")
        .def(
            "__init__",
            [](Pull* self, double K, double velocity, int group_mask, int couple_mask,
               const std::array<nb::object, 3>& direction, double r0, const std::string& mode) {
                new (self) Pull(K, velocity, group_mask, couple_mask, smd_direction(direction), r0, mode);
            },
            nb::arg("K"), nb::arg("velocity"), nb::kw_only(), nb::arg("group_mask"), nb::arg("couple_mask"),
            nb::arg("direction"), nb::arg("r0") = 0., nb::arg("mode") = "cvel")
        .def_prop_ro("com2", &Pull::com2, "Unwrapped second center of mass [length], or None for a tether.")
        .def_prop_ro("device", [](const Pull&) { return "cpu"; })
        .def_prop_ro("com", &Pull::com, "Unwrapped center of mass [length].")
        .def_prop_ro("force", &Pull::force, "Total applied force [energy/length].")
        .def_prop_ro("projected_force", &Pull::projected_force,
                     "Force along the current coupling or initial tether direction [energy/length].")
        .def_prop_ro("current_target", &Pull::current_target, "Target R used for this force [length].")
        .def_prop_ro("next_target", &Pull::next_target, "Advanced target R [length].")
        .def_prop_ro("distance", &Pull::distance, "Full group separation or distance to the anchor [length].")
        .def_prop_ro("last_energy", &Pull::last_energy, "Spring energy [energy].")
        .def_prop_ro("accumulated_work", &Pull::accumulated_work, "Signed pulling work since setup [energy].");
    md.def("set_evaluator", &MdHandle::set_wall<Pull>, nb::arg("pull"), nb::keep_alive<1, 2>());
    using Spring = cpu::md::FixSpringSelf;
    nb::class_<Spring>(m, "FixSpringSelf",
                       "Tether atoms to initial unwrapped positions. K is energy/length² "
                       "in run units. Choose xyz, xy, xz, yz, x, y or z and optionally "
                       "an initial type_id. Continued runs retain the same origins.")
        .def(nb::init<double, std::string, std::optional<int>>(), nb::arg("K"), nb::arg("direction") = "xyz",
             nb::arg("type_id") = nb::none())
        .def(nb::init<double, double, BigInt, BigInt, std::string, std::optional<int>>(), nb::arg("K"),
             nb::arg("K_stop"), nb::arg("first"), nb::arg("last"), nb::arg("direction") = "xyz",
             nb::arg("type_id") = nb::none())
        .def_prop_ro("device", [](const Spring&) { return "cpu"; })
        .def_prop_ro("ramp", &spring_ramp, "Configured (K_stop, first, last) or None for constant stiffness.")
        .def_prop_ro("last_energy", &Spring::last_energy, "Spring energy in run units.");
    md.def("set_evaluator", &MdHandle::set_wall<Spring>, nb::arg("spring"), nb::keep_alive<1, 2>());
    using Couple = cpu::md::FixSpringCouple;
    nb::class_<Couple>(
        m, "FixSpringCouple",
        "Couple unwrapped centers of mass in single-rank Verlet. Use two distinct positive bits of "
        "atoms.group_mask. Shared atoms receive both mass-weighted loads. Subtract offset from B minus A, "
        "omitting None axes. K is energy/length², offset and r0 are lengths. The radius has a floor of "
        "1e-10. No virial is added. Attach once per live MD driver with set_evaluator. "
        "If all components accept edits, Verlet refreshes membership and masses before the next half-kick.")
        .def(nb::init<double, int, int, std::array<std::optional<double>, 3>, double>(), nb::arg("K"),
             nb::arg("group_a"), nb::arg("group_b"), nb::arg("offset"), nb::arg("r0") = 0.)
        .def_prop_ro("device", [](const Couple&) { return "cpu"; })
        .def_prop_ro("K", &Couple::stiffness)
        .def_prop_ro("group_a", &Couple::group_a)
        .def_prop_ro("group_b", &Couple::group_b)
        .def_prop_ro("offset", &Couple::offset)
        .def_prop_ro("r0", &Couple::r0)
        .def_prop_ro("com_a", &Couple::com_a, "Unwrapped center of mass of A [length].")
        .def_prop_ro("com_b", &Couple::com_b, "Unwrapped center of mass of B [length].")
        .def_prop_ro("force", &Couple::force, "Load on A [energy/length].")
        .def_prop_ro("reaction", &Couple::reaction, "Load on B [energy/length].")
        .def_prop_ro("signed_force", &Couple::signed_force, "Force magnitude, negative in compression [energy/length].")
        .def_prop_ro("last_energy", &Couple::last_energy, "Spring energy in run units.");
    md.def("set_evaluator", &MdHandle::set_wall<Couple>, nb::arg("spring"), nb::keep_alive<1, 2>());
    using Tether = cpu::md::FixSpringTether;
    nb::class_<Tether>(m, "FixSpringTether",
                       "Restrain the unwrapped center of mass in single-rank Verlet. "
                       "Register each spring once with MD.set_evaluator. "
                       "Use a separate instance for each live MD driver. "
                       "K is energy/length². anchor and r0 are lengths. None excludes an axis. "
                       "Match any shared bit in atoms.group_mask or omit group_mask for all atoms. "
                       "The radius has a floor of 1e-10 in run units. No virial is added.")
        .def(nb::init<double, std::array<std::optional<double>, 3>, double, std::optional<int>>(), nb::arg("K"),
             nb::arg("anchor"), nb::arg("r0") = 0., nb::arg("group_mask") = nb::none())
        .def_prop_ro("device", [](const Tether&) { return "cpu"; })
        .def_prop_ro("K", &Tether::stiffness)
        .def_prop_ro("anchor", &Tether::anchor)
        .def_prop_ro("r0", &Tether::r0)
        .def_prop_ro("group_mask", &Tether::group_mask)
        .def_prop_ro("com", &Tether::com, "Unwrapped center of mass [length].")
        .def_prop_ro("force", &Tether::force, "Total force on the group [energy/length].")
        .def_prop_ro("reaction", &Tether::reaction, "Force on the support [energy/length].")
        .def_prop_ro("signed_force", &Tether::signed_force, "Force magnitude, negative in compression [energy/length].")
        .def_prop_ro("last_energy", &Tether::last_energy, "Spring energy in run units.");
    md.def("set_evaluator", &MdHandle::set_wall<Tether>, nb::arg("spring"), nb::keep_alive<1, 2>());
    using Region = cpu::md::FixWallRegion;
    nb::class_<Region>(m, "FixWallRegion",
                       "Single-rank harmonic wall about center. Omit axis for a sphere or choose 0/1/2 "
                       "for an infinite x/y/z cylinder. Use run lengths and epsilon in energy/length². "
                       "Selected atoms must stay strictly 'in' or 'out' in Cartesian coordinates. "
                       "Omit group_mask for all atoms or select shared bits of atoms.group_mask. "
                       "At the interior centre or axis the wall exerts no force and adds no energy.")
        .def(nb::init<std::array<double, 3>, double, std::string, double, double, std::optional<int>,
                      std::optional<int>>(),
             nb::arg("center"), nb::arg("radius"), nb::arg("side"), nb::arg("epsilon"), nb::arg("cutoff"),
             nb::arg("axis") = nb::none(), nb::arg("group_mask") = nb::none())
        .def_prop_ro("device", [](const Region&) { return "cpu"; })
        .def_prop_ro("center", &Region::center)
        .def_prop_ro("radius", &Region::radius)
        .def_prop_ro("side", &Region::side)
        .def_prop_ro("epsilon", &Region::epsilon)
        .def_prop_ro("cutoff", &Region::cutoff)
        .def_prop_ro("axis", &Region::axis)
        .def_prop_ro("group_mask", &Region::group_mask)
        .def_prop_ro("last_energy", &Region::last_energy, "Last wall energy in run units.")
        .def_prop_ro("last_reaction", &Region::last_reaction, "Negative sum of wall forces on atoms in run units.")
        .def("distance", &Region::distance, nb::arg("point"),
             "Signed gap in run lengths, positive on the allowed side.");
    md.def("set_evaluator", &MdHandle::set_wall<Region>, nb::arg("wall"), nb::keep_alive<1, 2>());
    auto bind_wall = [&]<typename Wall>(const char* name) {
        nb::class_<Wall> wall(m, name,
                              "Planar wall in run units. Axis 0/1/2, "
                              "side -1 low or +1 high.");
        if constexpr (std::is_same_v<Wall, cpu::md::FixWallHarmonic>)
        {
            wall.def(nb::init<int, int, double, double, double>(), nb::arg("axis"), nb::arg("side"),
                     nb::arg("wall_pos"), nb::arg("epsilon"), nb::arg("cutoff"),
                     "Repel atoms with energy epsilon * (cutoff - d)^2 for 0 < d < cutoff. "
                     "Use lengths for wall_pos and cutoff and energy/length² for epsilon.")
                .def_prop_ro("side", &Wall::side, "Low (-1) or high (+1) face.")
                .def_prop_ro("wall_pos", &Wall::wall_pos, "Plane coordinate in run length units.")
                .def_prop_ro("epsilon", &Wall::epsilon, "Quadratic coefficient in energy/length².")
                .def_prop_ro("cutoff", &Wall::cutoff, "Distance from the plane where repulsion ends.");
        }
        else if constexpr (std::is_same_v<Wall, cpu::md::FixWallMorse>)
        {
            wall.def(nb::init<int, int, double, double, double, double, double>(), nb::arg("axis"), nb::arg("side"),
                     nb::arg("wall_pos"), nb::arg("epsilon"), nb::arg("alpha"), nb::arg("r0"), nb::arg("cutoff"),
                     "Shifted Morse energy with well depth epsilon, inverse length "
                     "alpha and equilibrium distance r0.");
        }
        else
        {
            wall.def(nb::init<int, int, double, double, double, double>(), nb::arg("axis"), nb::arg("side"),
                     nb::arg("wall_pos"), nb::arg("epsilon"), nb::arg("sigma"), nb::arg("cutoff"));
        }
        if constexpr (std::is_same_v<Wall, cpu::md::FixWallLJ1043>)
        {
            wall.def_prop_ro("last_energy", &Wall::last_energy);
        }
        else
        {
            wall.def_prop_ro("last_reaction", &Wall::last_reaction, "Signed force on the wall along its axis.");
            wall.def_prop_ro("device", [](const Wall&) { return "cpu"; });
            md.def("set_evaluator", &MdHandle::set_wall<Wall>, nb::arg("wall"), nb::keep_alive<1, 2>());
        }
        if constexpr (ConfiningWalls::contains<Wall>)
        {
            wall.def_prop_ro("axis", &Wall::axis, "Normal axis (0=x, 1=y, 2=z).");
            md.def("set_observer", &MdHandle::set_wall<Wall>, nb::arg("comp"), nb::keep_alive<1, 2>());
        }
        else
        {
            md.def("set_observer", &MdHandle::set_local_observer_<Wall>, nb::arg("comp"), nb::keep_alive<1, 2>());
        }
        return wall;
    };
    bind_wall.operator()<cpu::md::FixWallHarmonic>("FixWallHarmonic");
    bind_wall.operator()<cpu::md::FixWallLJ93>("FixWallLJ93")
        .def(nb::init<int, int, double, double, double, double, double, BigInt, BigInt>(), nb::arg("axis"),
             nb::arg("side"), nb::arg("wall_pos"), nb::arg("epsilon"), nb::arg("sigma"), nb::arg("cutoff"),
             nb::arg("stop"), nb::arg("first"), nb::arg("last"),
             "Move the face to stop over inclusive Verlet steps [first, last].")
        .def_prop_ro("ramp", &wall_ramp, "Prescribed (stop, first, last) or None for a fixed face.");
    bind_wall.operator()<cpu::md::FixWallLJ126>("FixWallLJ126");
    bind_wall.operator()<cpu::md::FixWallMorse>("FixWallMorse");
    bind_wall.operator()<cpu::md::FixWallLJ1043>("FixWallLJ1043");
    md.def("set_observer", &MdHandle::set_sites, nb::arg("comp"),
           "Snapshot the table and install placement and redistribution at their "
           "default orders.");
    md.def(nb::init<>())
        .def(
            "set_capture_buffer_bytes",
            [](MdHandle& self, std::uint64_t bytes) {
                self.require_configurable_("set_capture_buffer_bytes");
                self.driver().set_capture_buffer_bytes(bytes);
            },
            nb::arg("bytes"),
            "Byte budget of the driver's shared asynchronous capture buffer; "
            ">= 1. Carried by the MPI launcher.")
        .def(
            "capture_stats", [](const MdHandle& self) { return capture_stats_dict(self.driver().capture_stats()); },
            "Capture-buffer accounting of the driver's last run.")
        .def("set_adaptive_timestep", &MdHandle::set_adaptive_timestep, nb::arg("xmax"), nb::kw_only(),
             nb::arg("every") = 1, nb::arg("tmin") = nb::none(), nb::arg("tmax") = nb::none(),
             nb::arg("emax") = nb::none(), nb::arg("group_mask") = nb::none(),
             "Limit the upcoming Verlet interval by predicted displacement and optional work.")
        .def_prop_ro(
            "adaptive_timestep", [](const MdHandle& self) { return self.driver().adaptive_timestep(); },
            nb::rv_policy::reference_internal)
        .def_prop_ro("barostat_reference_temperature", &MdHandle::barostat_reference_temperature)
        .def_prop_ro("timestep", [](const MdHandle& self) { return self.driver().timestep(); })
        .def_prop_ro("time", [](const MdHandle& self) { return self.driver().time(); })
        .def(
            "set_respa",
            [](MdHandle& self, std::vector<int> loop, const std::map<std::string, int>& levels) {
                self.set_respa_(std::move(loop), levels);
            },
            nb::arg("loop"), nb::arg("levels") = std::map<std::string, int>{},
            "Multiple-timestep rRESPA: ``loop`` is ``[n1, ..., n(N-1)]``; "
            "``levels`` maps bond, angle, dihedral, improper, pair or kspace "
            "to a level counted from 1 (innermost). Unset terms default to: "
            "bond innermost, angle with bond, dihedral with angle, improper "
            "with dihedral, pair outermost, kspace with pair. Single rank. "
            "efield and addforce levels are independent and default to outermost. "
            "Langevin acts at the outermost post_force with the outer "
            "timestep. Use set_run_span for a ramp across runs. The first "
            "run() rejects unsupported fixes such as standalone NoseHoover.")
        .def(
            "set_integrator",
            [](MdHandle& self, const cpu::task::VelocityVerletParams& p) {
                self.set_categorical("set_integrator", p, cpu::md::VelocityVerlet{p.dt});
            },
            nb::arg("comp"), "Set the integrator (VelocityVerlet).")
        .def(
            "set_integrator",
            [](MdHandle& self, const cpu::task::NoseHooverNhParams& p) {
                self.set_categorical("set_integrator", p,
                                     cpu::md::NoseHooverNH{p.T_target, p.tau_T, p.P_target, p.tau_P, p.dt, p.drag,
                                                           p.mtchain, p.mpchain, p.couple_axis, ramp_end(p.T_stop)});
            },
            nb::arg("comp"),
            "Install NoseHooverNH in place of VelocityVerlet. With tau_T=0 an external bath is optional.")
        .def(
            "set_integrator",
            [](MdHandle& self, const cpu::task::ParrinelloRahmanNptParams& p) {
                self.set_categorical("set_integrator", p,
                                     cpu::md::ParrinelloRahmanNPT{p.T_target, p.P_target, p.tau_T, p.tau_P, p.dt});
            },
            nb::arg("comp"),
            "Set the integrator. ParrinelloRahmanNPT is the full-cell "
            "(shearable) variant of the same MTK NPT scheme and likewise "
            "takes the integrator slot.")
        .def(
            "set_integrator",
            [](MdHandle& self, const ATV::md::NvtSllodSpec& p) {
                self.set_nvt_sllod_(
                    cpu::md::NvtSllod{p.temperature_K, p.tau, p.dt, p.rate, p.direction, p.tchain, p.psllod});
            },
            nb::arg("comp"), "NVT SLLOD. Not mirrored into the MPI task payload.")
        .def("set_deform", &MdHandle::set_deform, nb::arg("mode"), nb::arg("rate"), nb::arg("dt"), nb::arg("axis") = 0)
        .def("set_deform_wiggle", &MdHandle::set_deform_wiggle, nb::arg("axis"), nb::arg("amplitude"),
             nb::arg("period"), nb::arg("velocity"), nb::arg("elapsed_steps"))
        .def(
            "set_barostat",
            [](MdHandle& self, const cpu::task::BerendsenBarostatParams& p) {
                self.set_categorical("set_barostat", p, cpu::md::Barostat{p.P_target, p.tau_P, p.dt, p.bulk_modulus});
            },
            nb::arg("comp"),
            "Set the barostat (BerendsenBarostat). Rides alongside the "
            "integrator and a thermostat rather than replacing them, so a "
            "full NPT run is set_integrator(VelocityVerlet) + "
            "set_thermostat(...) + set_barostat(BerendsenBarostat(...)). The "
            "slot is plural: each call appends another barostat.")
        .def(
            "set_thermostat",
            [](MdHandle& self, const cpu::task::NoseHooverParams& p) {
                self.set_categorical("set_thermostat", p, cpu::md::NoseHoover{p.T_start, p.tau_T, p.dt});
            },
            nb::arg("comp"), "Set the thermostat (NoseHoover).")
        .def(
            "set_thermostat",
            [](MdHandle& self, const cpu::task::FixLangevinParams& p) {
                self.set_categorical("set_thermostat", p,
                                     cpu::md::FixLangevin{p.T_start, ramp_end(p.T_stop), p.damp, p.dt, p.seed});
            },
            nb::arg("comp"), "Set the thermostat (Langevin).")
        .def(
            "set_thermostat",
            [](MdHandle& self, const cpu::task::FixCsvrParams& p) {
                self.set_categorical(
                    "set_thermostat", p,
                    cpu::md::FixCSVR{p.T_start, p.tau, p.dt, p.seed, p.types, cpu::task::csvr_bias(p.bias)});
            },
            nb::arg("comp"), "Set the thermostat (CSVR).")
        .def("set_thermostat", &MdHandle::set_berendsen, nb::arg("comp"),
             "Install a whole-system Berendsen thermostat for a local run.")
        .def("set_thermostat", &MdHandle::set_temp_rescale, nb::arg("comp"),
             "Install a deterministic TempRescale thermostat for a local run.")
        .def(
            "set_integrator",
            [](MdHandle& self, cpu::md::Brownian& move) {
                self.set_categorical("set_integrator",
                                     cpu::task::BrownianParams{move.dt(), move.D(), move.temperature(), move.seed()},
                                     move);
            },
            nb::arg("comp"), nb::keep_alive<1, 2>(), "Borrow a Brownian integrator and retain its task parameters.")
        .def("set_integrator", &MdHandle::set_local_integrator_<cpu::md::NVELimit>, nb::arg("comp"),
             nb::keep_alive<1, 2>(), "Borrow a displacement-limited Verlet integrator.")
        .def("set_integrator", &MdHandle::set_local_integrator_<cpu::md::RigidNVT>, nb::arg("comp"),
             nb::keep_alive<1, 2>(), "Borrow a rigid-body integrator for local fixed-cell MD.")
        .def("set_integrator", &MdHandle::set_local_integrator_<cpu::md::GearPC>, nb::arg("comp"),
             nb::keep_alive<1, 2>(),
             "Fifth-order Gear predictor-corrector, borrowed. Not mirrored "
             "into the MPI task payload.")
        .def("set_observer", &MdHandle::set_local_observer_<SpeciesDensityProfile>, nb::arg("comp"),
             nb::keep_alive<1, 2>(), "Borrow a species density profile for local MD.")
        .def("set_observer", &MdHandle::set_local_observer_<ClassicalPolarization>, nb::arg("comp"),
             nb::keep_alive<1, 2>(), "Borrow a classical polarization observer for local MD.")
        .def("set_observer", &MdHandle::set_local_observer_<PotentialProfile>, nb::arg("comp"), nb::keep_alive<1, 2>(),
             "Borrow a planar potential profile for local MD.")
        .def("set_observer", &MdHandle::set_local_observer_<Joint>, nb::arg("comp"), nb::keep_alive<1, 2>())
        .def("set_observer", &MdHandle::set_local_observer_<cpu::md::QEq>, nb::arg("comp"), nb::keep_alive<1, 2>())
        .def("set_observer", &MdHandle::set_local_observer_<BO>, nb::arg("comp"), nb::keep_alive<1, 2>())
        .def("set_observer", &MdHandle::set_local_observer_<Corr>, nb::arg("comp"), nb::keep_alive<1, 2>())
        .def("set_observer", &MdHandle::set_local_observer_<Cap>, nb::arg("comp"), nb::keep_alive<1, 2>())
        .def("set_observer", &MdHandle::set_local_observer_<Charge>, nb::arg("comp"), nb::keep_alive<1, 2>())
        .def("set_observer", &MdHandle::set_local_observer_<Elastance>, nb::arg("comp"), nb::keep_alive<1, 2>())
        .def("set_observer", &MdHandle::set_settle, nb::arg("comp"), "Copy the water list for local execution.")
        .def(
            "set_observer",
            [](MdHandle& self, cpu::ConfigurationalTemperature& observer) { self.set_local_observer_(observer); },
            nb::arg("comp"), nb::keep_alive<1, 2>(),
            "ConfigurationalTemperature observer, borrowed. Not mirrored "
            "into the MPI task payload.")
#ifdef ATV_HAS_FEM
        .def(
            "set_observer", [](MdHandle& self, cpu::ContinuumContact& contact) { self.set_solid_(contact); },
            nb::arg("comp"), nb::keep_alive<1, 2>(), "Borrow contact with the tetrahedral solid on the frame.")
        .def(
            "set_observer", [](MdHandle& self, cpu::ContinuumTie& tie) { self.set_solid_(tie); }, nb::arg("comp"),
            nb::keep_alive<1, 2>(),
            "Springs between atoms and a solid, borrowed. The frame carries "
            "the solid. Not mirrored into the MPI task payload.")
        .def(
            "set_observer", [](MdHandle& self, cpu::ElasticSolid& solid) { self.set_solid_(solid); }, nb::arg("comp"),
            nb::keep_alive<1, 2>(),
            "Elastic solid, borrowed. The frame carries its mesh. Not "
            "mirrored into the MPI task payload.")
#endif
        .def(
            "set_observer",
            [](MdHandle& self, const cpu::task::InitVelocityParams& p) {
                self.set_categorical("set_observer", p, cpu::md::InitVelocity{p.temperature, p.seed});
            },
            nb::arg("comp"), "Add an observer (e.g. InitVelocity).");

    md.def(
        "set_observer",
        [](MdHandle& self, const cpu::task::ZeroMomentumParams& p) {
            self.set_categorical("set_observer", p, cpu::md::ZeroMomentum{p.every});
        },
        nb::arg("comp"));
    md.def(
        "set_observer",
        [](MdHandle& self, const cpu::task::FixShakeParams& p) {
            self.set_categorical("set_observer", p, p.component<cpu::md::FixShake>());
        },
        nb::arg("comp"));
    md.def(
        "set_observer",
        [](MdHandle& self, const cpu::task::FixRattleParams& p) {
            self.set_categorical("set_observer", p, p.component<cpu::md::FixRattle>());
        },
        nb::arg("comp"));
    md.def(
        "set_observer",
        [](MdHandle& self, const cpu::task::FixLincsParams& p) {
            self.set_categorical("set_observer", p, p.component<cpu::md::FixLincs>());
        },
        nb::arg("comp"));

    // The set_evaluator slot is plural: every call appends another
    // energy/force source and they are summed. The typed spellings are what
    // Python's single `MD.set_evaluator` dispatches to by component type —
    // registered from `evaluator_setters.h`, the one place that knows the
    // eighteen force sources, because `Minimize` exposes the very same names.
    md.def(
        "set_evaluator",
        [](MdHandle& self, cpu::PimInducedDipole& term) { self.set_local_evaluator(term, "PimInducedDipole", true); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator", [](MdHandle& self, cpu::StillingerWeber& term) { self.set_local_evaluator(term, "sw"); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator",
        [](MdHandle& self, cpu::DispersionD3& term) { self.set_local_evaluator(term, "dispersion/d3"); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator", [](MdHandle& self, cpu::REBO& term) { self.set_local_evaluator(term, "rebo"); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator", [](MdHandle& self, cpu::AGNI& term) { self.set_local_evaluator(term, "agni"); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator", [](MdHandle& self, cpu::ADP& term) { self.set_local_evaluator(term, "adp"); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator", [](MdHandle& self, cpu::EAM& term) { self.set_local_evaluator(term, "eam"); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator", [](MdHandle& self, cpu::ReaxFFBonds& term) { self.set_local_evaluator(term, "reaxff/bonds"); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator", [](MdHandle& self, cpu::Tersoff& term) { self.set_local_evaluator(term, "tersoff"); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator",
        [](MdHandle& self, cpu::ThreeBodyTable& term) { self.set_local_evaluator(term, "three_body_table"); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator", [](MdHandle& self, cpu::PairLJPirani& pair) { self.set_local_evaluator(pair, "lj/pirani"); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator", [](MdHandle& self, cpu::UF3& term) { self.set_local_evaluator(term, "uf3"); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator", [](MdHandle& self, cpu::PairMieCut& pair) { self.set_local_evaluator(pair, "mie/cut"); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator", [](MdHandle& self, cpu::PairZBL& pair) { self.set_local_evaluator(pair, "zbl"); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator", [](MdHandle& self, cpu::PairSDK& pair) { self.set_local_evaluator(pair, "lj/spica"); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator",
        [](MdHandle& self, cpu::PairBuffered147& pair) { self.set_local_evaluator(pair, "buffered/14-7"); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator", [](MdHandle& self, cpu::PairE3B& pair) { self.set_local_evaluator(pair, "e3b"); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator",
        [](MdHandle& self, cpu::PairLJDipoleCut& pair) { self.set_local_evaluator(pair, "lj/cut/dipole/cut", true); },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator",
        [](MdHandle& self, cpu::PairLJSFDipoleSF& pair) { self.set_local_evaluator(pair, "lj/sf/dipole/sf", true); },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator",
        [](MdHandle& self, cpu::PairLJCutTip4pLong& pair) {
            self.set_local_evaluator(pair, "lj/cut/tip4p/long", true);
        },
        nb::arg("component"), nb::keep_alive<1, 2>());
#ifdef ATV_HAS_KSPACE
    md.def(
        "set_evaluator",
        [](MdHandle& self, cpu::KSpacePPPM& mesh) { self.set_local_evaluator(mesh, "pppm/tip4p", true); },
        nb::arg("component"), nb::keep_alive<1, 2>());
#endif
    md.def(
        "set_evaluator", [](MdHandle& self, cpu::electrodes::ChargingWork& work) { self.set_charging_work(work); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator",
        [](MdHandle& self, cpu::md::FixDfield& field) { self.set_local_evaluator(field, "FixDfield", true); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator", [](MdHandle& self, Gravity& gravity) { self.set_local_evaluator(gravity, "FixGravity"); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator",
        [](MdHandle& self, Wave& field) { self.set_local_evaluator(field, "FixOscillatingEfield", true); },
        nb::arg("component"), nb::keep_alive<1, 2>());
    python::bind_soft_pairs<cpu::PairLJSoft, cpu::PairCoulSoft>(md, [](MdHandle& self, auto& pair, bool coulomb) {
        self.set_local_evaluator(pair, coulomb ? "coul/soft" : "lj/soft", coulomb);
    });
#ifdef ATV_HAS_KSPACE
    md.def(
        "set_evaluator",
        [](MdHandle& self, const python::LJPMEParams& p) {
            self.set_unmirrored_evaluator(p.component(), "lj/pme", false);
        },
        nb::arg("evaluator"));
#endif
    md.def(
        "set_evaluator", [](MdHandle& self, cpu::Ewald2D& slab) { self.set_local_evaluator(slab, "ewald/2d", true); },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
    md.def(
        "set_evaluator",
        [](MdHandle& self, cpu::PeriodicFMM& fmm) { self.set_local_evaluator(fmm, "periodic/fmm", true); },
        nb::arg("evaluator"), nb::keep_alive<1, 2>());
    bind_evaluator_setters<false, true>(md,
                                        // set_evaluator_pw — the MD reading of the same component.
                                        "Append the plane-wave DFT evaluator as an MD force source — "
                                        "Born-Oppenheimer dynamics on a plane-wave Hamiltonian, meaning "
                                        "the electrons are re-converged at every geometry the nuclei "
                                        "reach, with analytic ionic forces (local Hellmann-Feynman + "
                                        "Ewald + Kleinman-Bylander) taken at the converged density. "
                                        "Takes no NeighborList (a plane-wave Hamiltonian is not a pair "
                                        "style) and reads the frame's 'atomic_number' column [Z]. Like "
                                        "any MD run it needs a per-atom 'mass' column [mass], and like "
                                        "any plane-wave run it needs a box.\n\n"
                                        "A force-producing step uses one electronic solve and contracts its "
                                        "accepted state for forces. The driver borrows this same method and "
                                        "keeps its Python owner alive; last_result() is populated on it. "
                                        "This local provider is not serialized to a launcher task.");

    md.def(
          "set_neighbor",
          [](MdHandle& self, const cpu::task::NeighborListParams& p) {
              self.set_categorical("set_neighbor", p, cpu::NeighborList<>{p.cutoff, p.skin});
          },
          nb::arg("comp"), "Set the neighbor list.")
        .def("set_pressure_series", &MdHandle::set_pressure_series, nb::arg("path"), nb::arg("every"),
             nb::arg("epsilon_ev"), nb::arg("direction"), "Write strain and reduced lab-frame pressure.")
        .def("set_thermo", &MdHandle::set_thermo, nb::arg("every"), nb::arg("keywords") = std::vector<std::string>{},
             "Print the thermo line every N steps.")
        .def(
            "set_record",
            [](MdHandle& self, const cpu::task::ThermoParams& p) {
                // Thermo as a record/observer-style component via set_thermo.
                self.set_categorical("set_record", p, cpu::Thermo{p.freq});
            },
            nb::arg("comp"), "Register a recorder; Thermo is installed via set_thermo cadence.")
#ifdef ATV_HAS_IO
        .def(
            "set_record",
            [](MdHandle& self, const cpu::task::XyzRecorderParams& p) {
                self.set_categorical("set_record", p, cpu::XyzRecorder{p.filename, p.freq});
            },
            nb::arg("comp"),
            "Register the XYZ trajectory recorder. Binds at end_of_step and "
            "writes one frame every freq steps; raises ValueError on an empty "
            "path or freq < 1.")
#endif
#ifdef ATV_HAS_IO
        .def(
            "set_record",
            [](MdHandle& self, const cpu::task::MrecRecorderParams& p) {
                self.set_categorical("set_record", p, cpu::MrecRecorder{p.path, p.every, p.flush_every, p.durable});
            },
            nb::arg("comp"),
            "Register the `*.mrec` trajectory recorder (cpu::MrecRecorder). "
            "Binds at end_of_step; raises ValueError on a path without the "
            ".mrec suffix or every < 1. Carried by the MPI launcher (rank-0 "
            "gather and write).")
#endif
        .def(
            "on",
            [](MdHandle& self, md::Phase phase) {
                // Refused HERE rather than at the builder's add(): on() is the
                // registration entry point, so a caller who has already run
                // gets the contract before constructing a component.
                self.require_configurable_("on");
                return MdPhaseBuilder{&self, phase};
            },
            nb::arg("phase"), nb::keep_alive<0, 1>(),
            "Bind PairLJCut, NeighborList, BondHarmonic, AngleHarmonic, "
            "DihedralMultiHarmonic, Thermo or FixEfield (post_force only). "
            "Use set_evaluator for other force sources.")
        .def(
            "build", [](MdHandle& self) { self.driver().build(); }, "Compile the execution plan.")
        .def("set_run_span", &MdHandle::set_run_span, nb::arg("nfirst"), nb::arg("nlast"),
             "Fix the Berendsen / TempRescale / Langevin / NoseHooverNH T_stop ramp to [nfirst, "
             "nlast] completed steps for a trajectory of several run() "
             "calls.")
        .def("run", &MdHandle::run, nb::arg("frame"), nb::arg("n_steps"),
             "Run MD on a molpy.Frame for n_steps. GIL released during "
             "compute; under the MPI launcher this dispatches ONE task to "
             "every rank and writes the gathered result back.\n\n"
             "A run() on the molpy.Frame the previous one returned, unedited, "
             "continues that trajectory: integrator history, thermostat "
             "variables, the step count and the recorders' step axis carry "
             "over, as on CUDA. An edit to that frame restarts what depends on "
             "the edited input (e.g. the Gear history after a velocity edit). "
             "Another molpy.Frame starts an independent simulation. A "
             "temperature ramp spans set_run_span's window, else the first "
             "run's [0, n_steps]; later chunks continue it. Without the "
             "launcher only: under it each call is one task.\n\n"
             "A completed run() freezes the configuration: the plan is "
             "compiled once, so every setter and on(phase) raises RuntimeError "
             "from here on. Running again is still allowed and re-runs that "
             "same plan.\n\n"
             "Raises RuntimeError before any compute if a charge reader is "
             "registered and the frame's 'atoms' block carries no 'charge' "
             "column [e] — a forgotten column is indistinguishable from "
             "deliberate zeros once the frame reaches C++, so it is caught "
             "here. Insert an explicit zero column to mean zero.")
        .def(
            "enable_profiling",
            [](MdHandle& self, const std::string& level) {
                require_local_profile();
                self.driver().enable_profiling(ATV::parse_profile_level(level));
            },
            nb::arg("level"),
            "Select what run() records into the driver's profile: 'off', "
            "'components' (one site per component launch, the CPU default), "
            "'scopes' (plus ATV_PROFILE_SCOPE regions) or 'trace' (plus a "
            "per-interval trace). Clears the samples recorded so far; the "
            "level sticks across runs. Raises ValueError on another name.")
        .def(
            "profile_json",
            [](const MdHandle& self) {
                require_local_profile();
                return self.driver().profile().json();
            },
            "The driver's profile as atomiverse.profile/1 JSON (this "
            "process's rank-local profile).");

    // ── PhaseBuilder escape hatch ──
    const int field_order = cpu::md::FixEfield{0, 0, 0}.default_bindings().front().order;
    nb::class_<MdPhaseBuilder>(m, "PhaseBuilder", "Fluent builder for explicit phase binding.")
        .def(
            "add_efield",
            [](MdPhaseBuilder& self, const cpu::task::FixEfieldParams& p, int order) {
                if (self.phase != ATV::md::Phase::post_force)
                {
                    throw nb::value_error("Use post_force for FixEfield or "
                                          "set_evaluator for the force phase");
                }
                self.handle->add_on_phase(p, cpu::md::FixEfield{p.Ex, p.Ey, p.Ez}, MDBinding{self.phase, order});
            },
            nb::arg("comp"), nb::arg("order") = field_order)
        .def(
            "add_pair_lj_cut",
            [](MdPhaseBuilder& self, const cpu::task::PairLJCutParams& p, int order) -> MdPhaseBuilder& {
                self.handle->add_on_phase(p, cpu::task::internal::make_pair_lj_cut(p), MDBinding{self.phase, order});
                return self;
            },
            nb::arg("comp"), nb::arg("order") = 0, nb::rv_policy::reference)
        .def(
            "add_neighbor_list",
            [](MdPhaseBuilder& self, const cpu::task::NeighborListParams& p, int order) -> MdPhaseBuilder& {
                self.handle->add_on_phase(p, cpu::NeighborList<>{p.cutoff, p.skin}, MDBinding{self.phase, order});
                return self;
            },
            nb::arg("comp"), nb::arg("order") = 0, nb::rv_policy::reference)
        .def(
            "add_bond_harmonic",
            [](MdPhaseBuilder& self, const cpu::task::BondHarmonicParams& p, int order) -> MdPhaseBuilder& {
                self.handle->add_on_phase(p, cpu::BondHarmonic{p.K, p.r0}, MDBinding{self.phase, order});
                return self;
            },
            nb::arg("comp"), nb::arg("order") = 0, nb::rv_policy::reference)
        .def(
            "add_angle_harmonic",
            [](MdPhaseBuilder& self, const cpu::task::AngleHarmonicParams& p, int order) -> MdPhaseBuilder& {
                self.handle->add_on_phase(p, cpu::AngleHarmonic{p.K, p.theta0}, MDBinding{self.phase, order});
                return self;
            },
            nb::arg("comp"), nb::arg("order") = 0, nb::rv_policy::reference)
        .def(
            "add_dihedral_multi_harmonic",
            [](MdPhaseBuilder& self, const cpu::task::DihedralMultiHarmonicParams& p, int order) -> MdPhaseBuilder& {
                self.handle->add_on_phase(p, cpu::DihedralMultiHarmonic{p.Cn}, MDBinding{self.phase, order});
                return self;
            },
            nb::arg("comp"), nb::arg("order") = 0, nb::rv_policy::reference)
        .def(
            "add_thermo",
            [](MdPhaseBuilder& self, const cpu::task::ThermoParams& p, int order) -> MdPhaseBuilder& {
                self.handle->add_on_phase(p, cpu::Thermo{p.freq}, MDBinding{self.phase, order});
                return self;
            },
            nb::arg("comp"), nb::arg("order") = 0, nb::rv_policy::reference);
}
