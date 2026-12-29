/// @file src/cpu/path/remd.cpp
#include "atomiverse/cpu/path/remd.h"

#include "atomiverse/cpu/path/internal/hremd_exchange.h"
#include "atomiverse/cpu/path/internal/remd_exchange.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <unordered_map>
#include <utility>

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/dynamics/fix_csvr.h"
#include "atomiverse/cpu/dynamics/init.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"

namespace ATV::cpu::path
{

void internal::validate_ladder(const std::vector<double>& temperatures, double dt, BigInt steps_per_exchange)
{
    if (temperatures.size() < 2)
        throw std::invalid_argument("Remd: need ≥ 2 temperatures");
    for (std::size_t i = 1; i < temperatures.size(); ++i)
    {
        if (!std::isfinite(temperatures[i]) || !(temperatures[i] > temperatures[i - 1]))
            throw std::invalid_argument("Remd: temperatures must be strictly increasing");
        if (!(temperatures[i] > 0.0) || !(temperatures[i - 1] > 0.0))
            throw std::invalid_argument("Remd: temperatures must be positive");
    }
    if (steps_per_exchange < 1)
        throw std::invalid_argument("Remd: steps_per_exchange must be ≥ 1");
    if (!std::isfinite(dt) || dt <= 0)
        throw std::invalid_argument("Remd: dt must be finite and positive");
}

void internal::validate_thermostat_tau(double thermostat_tau)
{
    if (!std::isfinite(thermostat_tau) || !(thermostat_tau > 0.0))
        throw std::invalid_argument("Remd: thermostat_tau must be finite and positive");
}

Remd::Remd(std::vector<double> temperatures, double dt, BigInt steps_per_exchange, std::uint64_t seed)
    : temperatures_(std::move(temperatures)), dt_(dt), steps_per_exchange_(steps_per_exchange), seed_(seed)
{
    internal::validate_ladder(temperatures_, dt, steps_per_exchange);
    expansion_ = std::make_unique<IdentityReplication>(temperatures_);
    exchange_rng_.seed(seed);
}

void Remd::set_units(std::string_view style)
{
    if (built_)
        throw std::logic_error("Remd: set the units before the first run");
    units_ = units::from_style(style);
}

void Remd::set_thermostat_tau(double tau)
{
    if (built_)
        throw std::logic_error("Remd: set thermostat_tau before the first run");
    internal::validate_thermostat_tau(tau);
    thermostat_tau_ = tau;
}

void Remd::set_program_builder(ProgramBuilder builder, void* user)
{
    if (built_)
        throw std::logic_error("Remd: set the program builder before the first run");
    builder_ = builder;
    builder_user_ = user;
}

void Remd::ensure_built_(cpu::Frame& frame)
{
    if (built_)
        return;
    if (!builder_)
        throw std::runtime_error("Remd: set_program_builder before run");

    // InitVelocity draws a Maxwell velocity proportional to 1/sqrt(m).
    const auto mass = frame.span(kAtom_mass);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if (!std::isfinite(mass[i]) || mass[i] <= 0)
            throw std::invalid_argument("Remd: supply finite positive atoms.mass for every atom");
    }

    const auto tags = std::as_const(frame).span(kAtom_tag);
    initial_tags_.assign(tags.data(), tags.data() + frame.nlocal());
    band_ = std::make_unique<ReplicaSet>(frame, *expansion_);
    const int n = band_->size();
    programs_.clear();
    programs_.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
    {
        const double t_i = temperatures_[static_cast<std::size_t>(i)];
        auto md = std::make_unique<cpu::md::MD>();
        md->set_units(units_.name());
        md->set_integrator(cpu::md::VelocityVerlet{dt_});
        // Independent InitVelocity stream per replica (seed ^ (i+1)).
        md->set_observer(cpu::md::InitVelocity{t_i, static_cast<unsigned>(seed_ ^ (i + 1u))});
        // The exchange test is the Metropolis rule for swapping between two
        // CANONICAL ensembles. Without a thermostat each replica is an NVE
        // trajectory carrying whatever its velocity draw gave it, β_i is a
        // label rather than a distribution, and the accept ratio measures
        // nothing.
        md->set_thermostat(
            cpu::md::FixCSVR{t_i, thermostat_tau_, dt_, static_cast<std::uint32_t>((seed_ * 2654435761u) ^ (i + 1u))});
        // MD samples kinetic observables before CSVR (+100). Exchanges
        // and cold-slot export need the velocities after its rescaling.
        md->on(ATV::md::Phase::end_of_step).add(cpu::md::KineticEnergy{}, 101);
        builder_(*md, t_i, builder_user_);
        // A replica run is one exchange interval: its end-of-run summary would print
        // once per replica per exchange interval. (The summary's reduction is over the
        // driver's domain communicator, so recording here would be safe.)
        md->enable_profiling(ProfileLevel::off);
        md->build();
        programs_.push_back(std::move(md));
    }
    built_ = true;
}

void Remd::propagate_()
{
    const int n = band_->size();
    for (int i = 0; i < n; ++i)
        programs_[static_cast<std::size_t>(i)]->run(band_->frame(i), steps_per_exchange_);
}

namespace internal
{
double exchange_probability(double kb, double ti, double tj, double ui, double uj)
{
    const double log_ratio = (1 / (kb * ti) - 1 / (kb * tj)) * (ui - uj);
    return log_ratio >= 0 ? 1 : std::exp(log_ratio);
}

void swap_replicas(Frame& left, Frame& right, double ti, double tj)
{
    const int n = left.nlocal();
    if (n != right.nlocal())
        throw std::runtime_error("Remd: different atom counts");
    const auto a = std::as_const(left).span(kAtom_tag);
    const auto b = std::as_const(right).span(kAtom_tag);
    // Independent neighbor sorts can permute the same atoms differently.
    const bool aligned = std::equal(a.data(), a.data() + n, b.data());
    std::unordered_map<TagInt, int> rows;
    if (!aligned)
    {
        rows.reserve(n);
        for (int i = 0; i < n; ++i)
            rows.emplace(b[i], i);
    }
    const double si = std::sqrt(ti / tj);
    const double sj = std::sqrt(tj / ti);
    auto xi = left.span(kAtom_x);
    auto yi = left.span(kAtom_y);
    auto zi = left.span(kAtom_z);
    auto xj = right.span(kAtom_x);
    auto yj = right.span(kAtom_y);
    auto zj = right.span(kAtom_z);
    auto fxi = left.span(kAtom_fx);
    auto fyi = left.span(kAtom_fy);
    auto fzi = left.span(kAtom_fz);
    auto fxj = right.span(kAtom_fx);
    auto fyj = right.span(kAtom_fy);
    auto fzj = right.span(kAtom_fz);
    auto images_i = left.span(kAtom_image);
    auto images_j = right.span(kAtom_image);
    auto vxi = left.span(kAtom_vx);
    auto vyi = left.span(kAtom_vy);
    auto vzi = left.span(kAtom_vz);
    auto vxj = right.span(kAtom_vx);
    auto vyj = right.span(kAtom_vy);
    auto vzj = right.span(kAtom_vz);
    for (int i = 0; i < n; ++i)
    {
        int j = i;
        if (!aligned)
        {
            auto it = rows.find(a[i]);
            if (it == rows.end())
                throw std::runtime_error("Remd: different replica tags");
            j = it->second;
        }
        std::swap(xi[i], xj[j]);
        std::swap(yi[i], yj[j]);
        std::swap(zi[i], zj[j]);
        // The common Hamiltonian makes the physical force travel with the coordinates.
        std::swap(fxi[i], fxj[j]);
        std::swap(fyi[i], fyj[j]);
        std::swap(fzi[i], fzj[j]);
        for (int axis = 0; axis < 3; ++axis)
            std::swap(images_i(i, axis), images_j(j, axis));
        std::swap(vxi[i], vxj[j]);
        std::swap(vyi[i], vyj[j]);
        std::swap(vzi[i], vzj[j]);
        vxi[i] *= si;
        vyi[i] *= si;
        vzi[i] *= si;
        vxj[j] *= sj;
        vyj[j] *= sj;
        vzj[j] *= sj;
    }
    // Collapse exports the decomposition alongside the total potential.
    for (const auto key : {kEnergy, kEnergyPair, kEnergyBond, kEnergyAngle, kEnergyDihedral, kEnergyImproper,
                           kEnergyElectronic, kEnergyChargingWork})
        std::swap(left.meta.get(key), right.meta.get(key));
    std::swap(left.meta.get(kStress), right.meta.get(kStress));
    std::swap(left.meta.get(kKinetic), right.meta.get(kKinetic));
    std::swap(left.meta.get(kStressKinetic), right.meta.get(kStressKinetic));

    // Heat exchanged with each bath stays in its temperature slot.
    const auto rescale = [](Frame& f, double scale) {
        f.meta.get(kKinetic) *= scale * scale;
        ATV::md::rescale_kinetic_stress(f.meta.get(kStressKinetic).data(), scale, scale, scale);
        f.meta.get(kConserved) = f.meta.get(kEnergy) + f.meta.get(kKinetic) + f.meta.get(kThermostatEnergy);
    };
    rescale(left, si);
    rescale(right, sj);
}

void collapse_cold(ReplicaSet& band, const IdentityReplication& expansion, Frame& out)
{
    const auto ordered = ordered_output(band, out);
    if (ordered.empty())
    {
        band.collapse_into(out, expansion);
    }
    else
    {
        expansion.collapse(ordered, out);
    }
}
} // namespace internal

void Remd::exchange_round_()
{
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    internal::exchange_round(
        *band_, units_.boltzmann_constant(), even_edges_, [&](int) { return u01(exchange_rng_); }, attempts_, accepts_);
    even_edges_ = !even_edges_;
}

void Remd::run(cpu::Frame& frame, BigInt n_exchanges)
{
    if (n_exchanges < 1)
        throw std::invalid_argument("Remd::run: n_exchanges must be ≥ 1");
    if (built_)
    {
        if (!completed_)
            throw std::logic_error("Remd: cannot continue a failed propagation");
        internal::ordered_output(*band_, frame);
    }
    ensure_built_(frame);
    completed_ = false;
    for (BigInt r = 0; r < n_exchanges; ++r)
    {
        propagate_();
        exchange_round_();
    }
    internal::collapse_cold(*band_, *expansion_, frame);
    completed_ = true;
}

Frame Remd::slot_frame(int index) const
{
    if (!completed_)
        throw std::logic_error("Remd: run successfully before reading a slot");
    if (index < 0 || index >= band_->size())
        throw std::out_of_range("Remd: slot index outside ladder");
    auto copy = band_->frame(index);
    if (copy.nlocal() != static_cast<int>(initial_tags_.size()) ||
        (!std::equal(initial_tags_.begin(), initial_tags_.end(), std::as_const(copy).span(kAtom_tag).data()) &&
         !copy.restore_import_order(initial_tags_.data(), copy.nlocal())))
        throw std::runtime_error("Remd: slot tags differ from input");
    return copy;
}

} // namespace ATV::cpu::path
