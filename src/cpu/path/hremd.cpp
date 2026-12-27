/// @file src/cpu/path/hremd.cpp
#include "atomiverse/cpu/path/hremd.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/dynamics/fix_csvr.h"
#include "atomiverse/cpu/dynamics/init.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"

namespace ATV {
namespace cpu {
namespace path {

HRemd::HRemd(std::vector<double> lambdas_, double temperature_, double dt_,
             int steps_per_exchange_, std::uint64_t seed_)
    : lambdas(std::move(lambdas_)), temperature(temperature_), dt(dt_),
      steps_per_exchange(steps_per_exchange_), seed(seed_) {
    if (lambdas.size() < 2)
        throw std::invalid_argument("HRemd: need ≥ 2 lambdas");
    for (std::size_t i = 1; i < lambdas.size(); ++i) {
        if (lambdas[i] == lambdas[i - 1])
            throw std::invalid_argument("HRemd: lambdas must be distinct");
    }
    if (!(temperature > 0.0))
        throw std::invalid_argument("HRemd: temperature must be > 0");
    if (steps_per_exchange < 1)
        throw std::invalid_argument("HRemd: steps_per_exchange must be ≥ 1");
    if (!(thermostat_tau > 0.0))
        throw std::invalid_argument("HRemd: thermostat_tau must be > 0");
    expansion_ = std::make_unique<IdentityReplication>(lambdas);
    exchange_rng_.seed(seed);
}

void HRemd::set_program_builder(ProgramBuilder builder, void* user) {
    builder_ = builder;
    builder_user_ = user;
}

void HRemd::set_energy_fn(EnergyFn fn, void* user) {
    energy_fn_ = fn;
    energy_user_ = user;
}

void HRemd::ensure_built_(cpu::Frame& frame) {
    if (built_)
        return;
    if (!builder_)
        throw std::runtime_error("HRemd: set_program_builder before run");
    if (!energy_fn_)
        throw std::runtime_error(
            "HRemd: set_energy_fn required for dual U(λ) exchange");

    // InitVelocity samples velocities proportional to 1/sqrt(mass).
    const auto mass = frame.span(kAtom_mass);
    for (int i = 0; i < frame.nlocal(); ++i)
        if (!std::isfinite(mass[i]) || mass[i] <= 0)
            throw std::invalid_argument(
                "HRemd: supply finite positive atoms.mass for every atom");

    programs_.clear();
    band_ = std::make_unique<ReplicaSet>(frame, *expansion_);
    const int n = band_->size();
    programs_.reserve(static_cast<std::size_t>(n));
    if (!(thermostat_tau > 0.0))
        throw std::invalid_argument("HRemd: thermostat_tau must be > 0");
    for (int i = 0; i < n; ++i) {
        auto md = std::make_unique<cpu::md::MD>();
        md->set_units(units.name());
        md->set_integrator(cpu::md::VelocityVerlet{dt});
        md->set_observer(cpu::md::InitVelocity{
            temperature, static_cast<unsigned>(seed ^ (i + 1u))});
        // The exchange test is the Metropolis rule for swapping between two
        // CANONICAL ensembles that differ only in their Hamiltonian. Without a
        // thermostat each replica is an NVE trajectory carrying whatever its
        // velocity draw gave it, β is a constant rather than a distribution,
        // and the accept ratio measures nothing.
        md->set_thermostat(cpu::md::FixCSVR{
            temperature, thermostat_tau, dt,
            static_cast<std::uint32_t>((seed * 2654435761u) ^ (i + 1u))});
        builder_(*md, lambdas[static_cast<std::size_t>(i)], builder_user_);
        // A replica run is one exchange interval: its end-of-run summary would print
        // once per replica per exchange interval. (The summary's reduction is over the
        // driver's domain communicator, so recording here would be safe.)
        md->enable_profiling(ProfileLevel::off);
        md->build();
        programs_.push_back(std::move(md));
    }
}

void HRemd::propagate_() {
    const int n = band_->size();
    for (int i = 0; i < n; ++i)
        programs_[static_cast<std::size_t>(i)]->run(band_->frame(i),
                                                    steps_per_exchange);
}

double HRemd::energy_at_(const cpu::Frame& frame, double lambda) {
    return energy_fn_(frame, lambda, energy_user_);
}

void HRemd::exchange_round_(bool even_edges) {
    const int n = band_->size();
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double beta = 1.0 / (units.boltzmann_constant() * temperature);
    for (int i = even_edges ? 0 : 1; i + 1 < n; i += 2) {
        ++attempts_;
        auto& fi = band_->frame(i);
        auto& fj = band_->frame(i + 1);
        const double li = lambdas[static_cast<std::size_t>(i)];
        const double lj = lambdas[static_cast<std::size_t>(i + 1)];
        // Dual evaluation: Δ = [U_i(x_j)+U_j(x_i)] − [U_i(x_i)+U_j(x_j)]
        const double Ui_xi = energy_at_(fi, li);
        const double Uj_xj = energy_at_(fj, lj);
        const double Ui_xj = energy_at_(fj, li);
        const double Uj_xi = energy_at_(fi, lj);
        const double dH = (Ui_xj + Uj_xi) - (Ui_xi + Uj_xj);
        const double arg = -beta * dH;
        const double p = (arg >= 0.0) ? 1.0 : std::exp(arg);
        if (u01(exchange_rng_) < p) {
            ++accepts_;
            // Swap configurations only (fixed T — no velocity rescale).
            const int nloc = fi.nlocal();
            if (fj.nlocal() != nloc)
                throw std::runtime_error(
                    "HRemd: replicas hold different atom counts — an exchange "
                    "swaps one configuration for another, so the two must be "
                    "the same system");
            // Pair the atoms by TAG, not by row. Each replica runs its own MD
            // program with its own neighbour list, and `atom_modify sort`
            // spatially reorders owned rows at its own cadence in each — so
            // two replicas that started identical do not stay row-aligned. A
            // row-wise swap would then hand replica i atom 7's coordinates
            // under atom 3's tag. (Same defect, same fix, as `Remd`.)
            const auto tag_i = fi.span(kAtom_tag);
            const auto tag_j = fj.span(kAtom_tag);
            std::unordered_map<TagInt, int> row_of_j;
            row_of_j.reserve(static_cast<std::size_t>(nloc));
            for (int b = 0; b < nloc; ++b)
                row_of_j.emplace(tag_j[b], b);
            for (int a = 0; a < nloc; ++a) {
                const auto it = row_of_j.find(tag_i[a]);
                if (it == row_of_j.end())
                    throw std::runtime_error(
                        "HRemd: replicas do not carry the same tags — an "
                        "exchange is a swap between two copies of ONE system");
                const int b = it->second;
                std::swap(fi.span(kAtom_x)[a], fj.span(kAtom_x)[b]);
                std::swap(fi.span(kAtom_y)[a], fj.span(kAtom_y)[b]);
                std::swap(fi.span(kAtom_z)[a], fj.span(kAtom_z)[b]);
                std::swap(fi.span(kAtom_vx)[a], fj.span(kAtom_vx)[b]);
                std::swap(fi.span(kAtom_vy)[a], fj.span(kAtom_vy)[b]);
                std::swap(fi.span(kAtom_vz)[a], fj.span(kAtom_vz)[b]);
            }
            // Hamiltonians stay in their slots when coordinates move.
            fi.meta.get(kEnergy) = Ui_xj;
            fj.meta.get(kEnergy) = Uj_xi;
        }
    }
}

void HRemd::run(cpu::Frame& frame, int n_exchanges) {
    if (n_exchanges < 1)
        throw std::invalid_argument("HRemd::run: n_exchanges must be ≥ 1");
    ensure_built_(frame);
    for (int r = 0; r < n_exchanges; ++r) {
        // The first propagation resolves evaluator selections. A failed
        // initialization must rebuild every replica from the corrected Frame.
        propagate_();
        built_ = true;
        exchange_round_(/*even_edges=*/(r % 2 == 0));
    }
    const auto& first = band_->frame(0);
    const int n = frame.nlocal();
    if (first.nlocal() != n)
        throw std::invalid_argument("HRemd: output atom count changed");
    const auto tags = frame.span(kAtom_tag);
    if (std::equal(tags.data(), tags.data() + n,
                   first.span(kAtom_tag).data())) {
        band_->collapse_into(frame, *expansion_);
        return;
    }
    // A replica can sort independently. Preserve its live MD row layout.
    std::vector<Replica> output;
    output.push_back({first, lambdas.front()});
    if (!output.front().frame.restore_import_order(tags.data(), n))
        throw std::invalid_argument("HRemd: output tags differ from replica");
    expansion_->collapse(output, frame);
}

} // namespace path
} // namespace cpu
} // namespace ATV
