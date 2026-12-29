#include "atomiverse/cpu/minimize/basin_hopping.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cpu/minimize/minimize.h"
#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

namespace ATV::cpu::minimizer
{

void internal::BasinAcceptance::on_start(const LoopState& state)
{
    attempts = accepted = 0;
    probability = 0;
    last_accepted = improved = false;
    energy = lowest = state.frame.meta.get(kEnergy);
    if (!converged || !std::isfinite(energy))
        throw std::runtime_error("BasinHopping requires a converged, finite initial minimum");
    thermal = state.runtime.units.thermal_energy(temperature);
    if (!std::isfinite(thermal) || thermal <= 0)
        throw std::invalid_argument("BasinHopping requires finite positive kBT");
}

Outcome internal::BasinAcceptance::after_stages(const LoopState& state)
{
    ++attempts;
    probability = 0;
    last_accepted = improved = false;
    if (!converged)
        return Outcome::Rollback;
    const double trial = state.frame.meta.get(kEnergy);
    if (!std::isfinite(trial))
        throw std::runtime_error("BasinHopping requires finite trial energy");
    probability = trial <= energy ? 1 : std::exp((energy - trial) / thermal);
    if (trial > energy && std::uniform_real_distribution<double>{}(rng) >= probability)
        return Outcome::Rollback;
    ++accepted;
    last_accepted = true;
    energy = trial;
    improved = trial < lowest;
    if (improved)
        lowest = trial;
    return Outcome::Commit;
}

void internal::BasinSnapshots::promote(Frame&& trial, bool improved)
{
    current = std::move(trial);
    if (improved)
        best = current;
}

BasinHopping::BasinHopping(Minimize& local, double temperature, double displacement, std::uint64_t seed,
                           BigInt max_iter)
    : local_(local), displacement_(displacement), seed_(seed), max_iter_(max_iter),
      acceptance_(install_outcome_(internal::BasinAcceptance{temperature}))
{
    if (!std::isfinite(temperature) || temperature <= 0 || !std::isfinite(displacement) || displacement <= 0 ||
        max_iter <= 0)
    {
        throw std::invalid_argument("BasinHopping requires finite positive "
                                    "temperature, displacement and max_iter");
    }
}

void BasinHopping::validate_components() const
{
    bool has_energy = false;
    bool has_force = false;
    for (const auto* component : local_.plan().components())
    {
        has_energy = has_energy || component->provides_energy();
        has_force = has_force || component->provides_force();
        if (dynamic_cast<const Optimizer*>(component) && component->requires_system_stress())
            throw std::invalid_argument("BasinHopping requires a fixed-cell optimizer");
    }
    if (!has_energy)
    {
        throw std::invalid_argument("BasinHopping requires energy. Register an energy source with "
                                    "Minimize.set_evaluator().");
    }
    if (!has_force)
    {
        throw std::invalid_argument("BasinHopping requires forces. Register a force source with "
                                    "Minimize.set_evaluator().");
    }
}

BigInt BasinHopping::run(Frame& frame, BigInt hops)
{
    if (frame.blocks.contains("fixed_axes"))
        throw std::invalid_argument("BasinHopping cannot preserve fixed_axes. Use fixed-cell Cartesian minimization.");
    if (hops < 0)
        throw std::invalid_argument("BasinHopping requires nonnegative hops");
#ifdef ATV_HAS_MPI
    int initialized = 0, ranks = 1;
    MPI_Initialized(&initialized);
    if (initialized)
        MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (ranks != 1)
        throw std::invalid_argument("BasinHopping requires a single rank");
#endif
    local_.build();
    validate_components();
    const bool masked = internal::mobile_count(frame, false).has_value();
    Context context{};
    context.units = units::for_frame(local_.units(), frame);
    acceptance_.rng.seed(seed_);
    Frame initial(frame);
    local_.run(initial, max_iter_);
    acceptance_.converged = local_.converged();
    start_outcome_(initial, context);
    internal::BasinSnapshots snapshots{std::move(initial)};
    std::uniform_real_distribution<double> move(-displacement_, displacement_);
    for (BigInt i = 0; i < hops; ++i)
    {
        Frame trial(snapshots.current);
        const auto* fixed = masked ? trial.span(internal::kAtomFixed).data() : nullptr;
        for (auto axis : {trial.span(kAtom_x), trial.span(kAtom_y), trial.span(kAtom_z)})
        {
            for (int atom = 0; atom < trial.nlocal(); ++atom)
            {
                if (!fixed || !fixed[atom])
                    axis[atom] += move(acceptance_.rng);
            }
        }

        // Run the complete local lifecycle outside component dispatch. Each
        // quench starts with fresh history and its own line-search callback.
        local_.run(trial, max_iter_);
        acceptance_.converged = local_.converged();
        if (decide_outcome_(trial, i, context) == Outcome::Commit)
            snapshots.promote(std::move(trial), acceptance_.improved);
    }
    frame = std::move(snapshots.best);
    return accepted();
}
} // namespace ATV::cpu::minimizer
