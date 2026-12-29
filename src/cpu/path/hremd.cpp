/// @file src/cpu/path/hremd.cpp
#include "atomiverse/cpu/path/hremd.h"

#include "atomiverse/cpu/path/internal/hremd_exchange.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/dynamics/fix_csvr.h"
#include "atomiverse/cpu/dynamics/init.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"

namespace ATV::cpu::path
{

HRemd::HRemd(std::vector<double> lambdas, double temperature, double dt, BigInt steps_per_exchange, std::uint64_t seed)
    : lambdas_(std::move(lambdas)), temperature_(temperature), dt_(dt), steps_per_exchange_(steps_per_exchange),
      seed_(seed)
{
    if (lambdas_.size() < 2)
        throw std::invalid_argument("HRemd: need ≥ 2 lambdas");
    for (std::size_t i = 1; i < lambdas_.size(); ++i)
    {
        if (lambdas_[i] == lambdas_[i - 1])
            throw std::invalid_argument("HRemd: lambdas must be distinct");
    }
    if (!(temperature > 0.0) || !std::isfinite(temperature))
        throw std::invalid_argument("HRemd: temperature must be finite and > 0");
    if (!(dt > 0.0) || !std::isfinite(dt))
        throw std::invalid_argument("HRemd: dt must be finite and > 0");
    if (steps_per_exchange < 1)
        throw std::invalid_argument("HRemd: steps_per_exchange must be ≥ 1");
    expansion_ = std::make_unique<IdentityReplication>(lambdas_);
    exchange_rng_.seed(seed);
}

void HRemd::set_units(std::string_view style)
{
    if (built_)
        throw std::logic_error("HRemd: set the units before the first run");
    units_ = units::from_style(style);
}

void HRemd::set_thermostat_tau(double tau)
{
    if (built_)
        throw std::logic_error("HRemd: set thermostat_tau before the first run");
    if (!(tau > 0.0) || !std::isfinite(tau))
        throw std::invalid_argument("HRemd: thermostat_tau must be finite and > 0");
    thermostat_tau_ = tau;
}

void HRemd::set_program_builder(ProgramBuilder builder, void* user)
{
    builder_ = builder;
    builder_user_ = user;
}

void HRemd::set_energy_fn(EnergyFn fn, void* user)
{
    energy_fn_ = fn;
    energy_user_ = user;
}

void HRemd::ensure_built_(cpu::Frame& frame)
{
    if (built_)
        return;
    if (!builder_)
        throw std::runtime_error("HRemd: set_program_builder before run");
    if (!energy_fn_)
        throw std::runtime_error("HRemd: set_energy_fn required for dual U(λ) exchange");

    // InitVelocity samples velocities proportional to 1/sqrt(mass).
    const auto mass = frame.span(kAtom_mass);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if (!std::isfinite(mass[i]) || mass[i] <= 0)
            throw std::invalid_argument("HRemd: supply finite positive atoms.mass for every atom");
    }

    programs_.clear();
    band_ = std::make_unique<ReplicaSet>(frame, *expansion_);
    const int n = band_->size();
    programs_.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
    {
        auto md = std::make_unique<cpu::md::MD>();
        md->set_units(units_.name());
        md->set_integrator(cpu::md::VelocityVerlet{dt_});
        md->set_observer(cpu::md::InitVelocity{temperature_, static_cast<unsigned>(seed_ ^ (i + 1u))});
        // The exchange test is the Metropolis rule for swapping between two
        // CANONICAL ensembles that differ only in their Hamiltonian. Without a
        // thermostat each replica is an NVE trajectory carrying whatever its
        // velocity draw gave it, β is a constant rather than a distribution,
        // and the accept ratio measures nothing.
        md->set_thermostat(cpu::md::FixCSVR{temperature_, thermostat_tau_, dt_,
                                            static_cast<std::uint32_t>((seed_ * 2654435761u) ^ (i + 1u))});
        // Slot zero is exported even when it skips or rejects the final swap.
        // Measure its velocities after CSVR (+100), as in Remd.
        if (i == 0)
            md->on(ATV::md::Phase::end_of_step).add(cpu::md::KineticEnergy{}, 101);
        builder_(*md, lambdas_[static_cast<std::size_t>(i)], builder_user_);
        // A replica run is one exchange interval: its end-of-run summary would print
        // once per replica per exchange interval. (The summary's reduction is over the
        // driver's domain communicator, so recording here would be safe.)
        md->enable_profiling(ProfileLevel::off);
        md->build();
        programs_.push_back(std::move(md));
    }
}

void HRemd::propagate_()
{
    const int n = band_->size();
    for (int i = 0; i < n; ++i)
        programs_[static_cast<std::size_t>(i)]->run(band_->frame(i), steps_per_exchange_);
}

void internal::swap_configurations(Frame& fi, Frame& fj)
{
    const int nloc = fi.nlocal();
    if (fj.nlocal() != nloc)
    {
        throw std::runtime_error("HRemd: replicas hold different atom counts — an exchange "
                                 "swaps one configuration for another, so the two must be "
                                 "the same system");
    }
    // Pair the atoms by TAG, not by row. Each replica runs its own MD program
    // with its own neighbour list, and the atom sort spatially reorders owned
    // rows at its own cadence in each — so two replicas that started identical
    // do not stay row-aligned. A row-wise swap would then hand replica i atom
    // 7's coordinates under atom 3's tag. (Same defect, same fix, as `Remd`.)
    const auto tag_j = std::as_const(fj).span(kAtom_tag);
    TagIndex row_of_j;
    row_of_j.reserve(static_cast<std::size_t>(nloc));
    for (int b = 0; b < nloc; ++b)
        row_of_j.emplace(tag_j[b], b);
    swap_configurations(fi, fj, row_of_j);
}

void internal::swap_configurations(Frame& fi, Frame& fj, const TagIndex& row_of_j)
{
    const int nloc = fi.nlocal();
    const auto tag_i = std::as_const(fi).span(kAtom_tag);
    // Resolve columns once, independent of replica size.
    const auto columns = [](Frame& f) {
        return std::array{f.span(kAtom_x),  f.span(kAtom_y),  f.span(kAtom_z),
                          f.span(kAtom_vx), f.span(kAtom_vy), f.span(kAtom_vz)};
    };
    auto left = columns(fi);
    auto right = columns(fj);
    for (int a = 0; a < nloc; ++a)
    {
        const auto it = row_of_j.find(tag_i[a]);
        if (it == row_of_j.end())
        {
            throw std::runtime_error("HRemd: replicas do not carry the same tags — an "
                                     "exchange is a swap between two copies of ONE system");
        }
        const int b = it->second;
        for (std::size_t c = 0; c < left.size(); ++c)
            std::swap(left[c][a], right[c][b]);
    }
}

std::vector<Replica> internal::ordered_output(const ReplicaSet& band, const Frame& frame)
{
    const auto& first = band.frame(0);
    const int n = frame.nlocal();
    if (first.nlocal() != n)
        throw std::invalid_argument("Replica exchange: output atom count changed");
    const auto tags = std::as_const(frame).span(kAtom_tag);
    if (std::equal(tags.data(), tags.data() + n, std::as_const(first).span(kAtom_tag).data()))
        return {};
    std::vector<Replica> output;
    output.push_back({first, band.parameter(0)});
    if (!output.front().frame.restore_import_order(tags.data(), n))
        throw std::invalid_argument("Replica exchange: output tags differ from replica");
    return output;
}

void HRemd::run(cpu::Frame& frame, BigInt n_exchanges)
{
    if (n_exchanges < 1)
        throw std::invalid_argument("HRemd::run: n_exchanges must be ≥ 1");
    if (built_)
        internal::ordered_output(*band_, frame);
    ensure_built_(frame);
    const double beta = 1.0 / (units_.boltzmann_constant() * temperature_);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (BigInt r = 0; r < n_exchanges; ++r)
    {
        // The first propagation resolves evaluator selections. A failed
        // initialization must rebuild every replica from the corrected Frame.
        propagate_();
        built_ = true;
        internal::hremd_exchange_round(
            *band_, beta, r % 2 == 0, energy_fn_, energy_user_, [&] { return u01(exchange_rng_); },
            // MD setup refreshes the force, virial, energy components and
            // post-CSVR kinetic tensor without advancing either bath.
            [&](int slot, Frame& f) { programs_[slot]->run(f, 0); }, attempts_, accepts_);
    }
    auto ordered = internal::ordered_output(*band_, frame);
    if (ordered.empty())
    {
        band_->collapse_into(frame, *expansion_);
    }
    else
    {
        expansion_->collapse(ordered, frame);
    }
}

} // namespace ATV::cpu::path
