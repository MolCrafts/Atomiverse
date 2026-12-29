/// @file src/cpu/path/hremd.cpp
#include "atomiverse/cpu/path/hremd.h"

#include "atomiverse/cpu/path/internal/hremd_exchange.h"
#if defined(ATV_HAS_MD) && defined(ATV_HAS_EVALUATE)
#include "atomiverse/cpu/frame/input_snapshot.h"
#include "atomiverse/cpu/path/internal/hremd_soft.h"
#endif
#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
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
    std::set<double> unique;
    for (double lambda : lambdas_)
    {
        if (!std::isfinite(lambda) || !unique.insert(lambda).second)
            throw std::invalid_argument("HRemd: lambdas must be finite and distinct");
    }
    assignment_.resize(lambdas_.size());
    std::iota(assignment_.begin(), assignment_.end(), 0);
    if (!(temperature > 0.0) || !std::isfinite(temperature))
        throw std::invalid_argument("HRemd: temperature must be finite and > 0");
    if (!(dt > 0.0) || !std::isfinite(dt))
        throw std::invalid_argument("HRemd: dt must be finite and > 0");
    if (steps_per_exchange < 1)
        throw std::invalid_argument("HRemd: steps_per_exchange must be ≥ 1");
    expansion_ = std::make_unique<IdentityReplication>(lambdas_);
    exchange_rng_.seed(seed);
}

HRemd::~HRemd() = default;

namespace
{
void require_masses(const Frame& frame)
{
    const auto mass = frame.span(kAtom_mass);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if (!std::isfinite(mass[i]) || mass[i] <= 0)
            throw std::invalid_argument("HRemd: supply finite positive atoms.mass for every atom");
    }
}
} // namespace

#if defined(ATV_HAS_MD) && defined(ATV_HAS_EVALUATE)
internal::HRemdSoft& HRemd::configure_soft_()
{
    if (built_ || (!soft_ && (builder_ || energy_fn_)))
        throw std::logic_error("HRemd: configure soft-core components before run and without callbacks");
    if (!soft_)
    {
        soft_ = std::make_unique<internal::HRemdSoft>();
        builder_ = [](cpu::md::MD& md, double lambda, void* user) {
            static_cast<internal::HRemdSoft*>(user)->install(md, lambda, true);
        };
        builder_user_ = soft_.get();
    }
    return *soft_;
}

void HRemd::set_evaluator(double epsilon, double sigma, double cutoff, double alpha, double power)
{
    configure_soft_().set_pair(epsilon, sigma, cutoff, alpha, power, lambdas_);
}

void HRemd::set_evaluator(std::vector<double> stiffness, std::vector<double> length)
{
    configure_soft_().set_bonds(std::move(stiffness), std::move(length));
}

void HRemd::set_neighbor(double cutoff, std::optional<double> skin) { configure_soft_().set_neighbor(cutoff, skin); }

HRemd::Decision HRemd::attempt(Frame& x, Frame& y, int left, double draw) const
{
    if (!soft_ || &x == &y || left < 0 || static_cast<std::size_t>(left) >= lambdas_.size() - 1 ||
        !(draw >= 0 && draw < 1))
        throw std::invalid_argument("HRemd: require soft-core slots, distinct Frames, valid edge and draw in [0,1)");
    for (const auto* f : {&x, &y})
    {
        require_masses(*f);
        soft_->validate(*f, units_.style);
    }
    Frame a(x);
    Frame b(y);
    a.set_nghost(0);
    b.set_nghost(0);
    const int n = x.nlocal();
    if (n != y.nlocal() || (n > 1 && !b.restore_import_order(std::as_const(x).span(kAtom_tag).data(), n)))
        throw std::invalid_argument("HRemd: match unique tags on the two Frames");
    // Endpoints may be reversed or stored in a different order. Compare
    // the undirected typed multigraph separately from fixed atom columns.
    const auto fixed = [](std::string_view block, const ColumnRef& col) {
        return FrameInputSnapshot::state_input(block, col) && !(col.flags & (kColCount | kColTopology)) &&
               col.key != "image" && col.key != "x" && col.key != "y" && col.key != "z" && col.key != "vx" &&
               col.key != "vy" && col.key != "vz";
    };
    const auto graph = [](const Frame& f) {
        std::vector<std::tuple<TagInt, TagInt, int>> bonds;
        const auto tags = f.span(kAtom_tag);
        const auto counts = f.span(kAtom_num_bond);
        const auto partners = f.span(kAtom_bond_atom);
        const auto types = f.span(kAtom_bond_type);
        for (int i = 0; i < f.nlocal(); ++i)
        {
            for (int k = 0; k < counts[i]; ++k)
                bonds.emplace_back(std::min(tags[i], partners(i, k)), std::max(tags[i], partners(i, k)), types(i, k));
        }
        std::ranges::sort(bonds);
        return bonds;
    };
    FrameInputSnapshot inputs;
    inputs.capture(a, fixed);
    if (inputs.changes(b, fixed) != InputChange::None || units::reduced_reference(a) != units::reduced_reference(b) ||
        graph(a) != graph(b))
        throw std::invalid_argument("HRemd: match atom identity, masses, units, box and typed bonds");

    Frame cross_a(a);
    Frame cross_b(b);
    internal::swap_configurations(cross_a, cross_b);
    const auto evaluate = [&](int slot, Frame& local, Frame& incoming) {
        Evaluate eval;
        eval.set_units(units_.name());
        soft_->install(eval, lambdas_[slot], true);
        eval.enable_profiling(ProfileLevel::off);
        eval.build();
        eval.run(local);
        eval.run(incoming);
    };
    evaluate(left, a, cross_a);
    evaluate(left + 1, b, cross_b);
    const auto trial =
        internal::HRemdSoft::proposal(a, b, cross_a.meta.get(kEnergyPair), cross_b.meta.get(kEnergyPair));
    const auto result = trial.decide(left, 1.0 / (units_.boltzmann_constant() * temperature_), draw);
    auto& final_a = result.accepted ? cross_a : a;
    auto& final_b = result.accepted ? cross_b : b;
    final_a.set_nghost(0);
    final_b.set_nghost(0);
    if (n > 1 && !final_b.restore_import_order(std::as_const(y).span(kAtom_tag).data(), n))
        throw std::runtime_error("HRemd: trial changed atom identity");
    x = std::move(final_a);
    y = std::move(final_b);
    return result;
}
#endif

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
    if (built_)
        throw std::logic_error("HRemd: configure callbacks before run");
#if defined(ATV_HAS_MD) && defined(ATV_HAS_EVALUATE)
    if (soft_)
        throw std::logic_error("HRemd: cannot mix callbacks and soft-core components");
#endif
    builder_ = builder;
    builder_user_ = user;
}

void HRemd::set_energy_fn(EnergyFn fn, void* user)
{
    if (built_)
        throw std::logic_error("HRemd: configure callbacks before run");
#if defined(ATV_HAS_MD) && defined(ATV_HAS_EVALUATE)
    if (soft_)
        throw std::logic_error("HRemd: cannot mix callbacks and soft-core components");
#endif
    energy_fn_ = fn;
    energy_user_ = user;
}

void HRemd::ensure_built_(cpu::Frame& frame)
{
    if (built_)
        return;
    if (!builder_)
        throw std::runtime_error("HRemd: set_program_builder before run");
    require_masses(frame);
#if defined(ATV_HAS_MD) && defined(ATV_HAS_EVALUATE)
    if (soft_)
    {
        soft_->validate(frame, units_.style);
        soft_->prepare(lambdas_, units_.name());
    }
    else
#endif
    {
        if (!energy_fn_)
            throw std::runtime_error("HRemd: set_energy_fn required for dual U(λ) exchange");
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
        // Snapshots expose every slot. Measure velocities after CSVR (+100).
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
    const auto tags = std::as_const(fi).span(kAtom_tag);
    if (row_of_j.size() != static_cast<std::size_t>(nloc) ||
        !std::all_of(tags.data(), tags.data() + nloc, [&](TagInt tag) { return row_of_j.contains(tag); }))
        throw std::invalid_argument("HRemd: replicas must carry the same unique tags");
    swap_configurations(fi, fj, row_of_j);
    auto ix = fi.span(kAtom_image);
    auto iy = fj.span(kAtom_image);
    for (int a = 0; a < nloc; ++a)
    {
        const int b = row_of_j.at(tags[a]);
        for (int d = 0; d < 3; ++d)
            std::swap(ix(a, d), iy(b, d));
    }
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
        throw std::invalid_argument("HRemd: output atom count changed");
    const auto tags = std::as_const(frame).span(kAtom_tag);
    if (std::equal(tags.data(), tags.data() + n, std::as_const(first).span(kAtom_tag).data()))
        return {};
    std::vector<Replica> output;
    output.push_back({first, band.parameter(0)});
    if (!output.front().frame.restore_import_order(tags.data(), n))
        throw std::invalid_argument("HRemd: output tags differ from replica");
    return output;
}

Frame HRemd::replica(int index) const
{
    if (!built_ || index < 0 || index >= band_->size())
        throw std::out_of_range("HRemd: invalid replica index or run not started");
    Frame copy(band_->frame(index));
    copy.set_nghost(0);
    if (copy.nlocal() > 1 && !copy.restore_import_order(caller_tags_.data(), copy.nlocal()))
        throw std::runtime_error("HRemd: replica tags changed");
    return copy;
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
    const auto propose = [&](int i, const Frame& x, const Frame& y) -> internal::Proposal {
#if defined(ATV_HAS_MD) && defined(ATV_HAS_EVALUATE)
        if (soft_)
        {
            const double li_y = soft_->cross_pair(i, y);
            const double lj_x = soft_->cross_pair(i + 1, x);
            return internal::HRemdSoft::proposal(x, y, li_y, lj_x);
        }
#endif
        const double li = lambdas_[i];
        const double lj = lambdas_[i + 1];
        const double ui_x = energy_fn_(x, li, energy_user_);
        const double uj_y = energy_fn_(y, lj, energy_user_);
        const double ui_y = energy_fn_(y, li, energy_user_);
        const double uj_x = energy_fn_(x, lj, energy_user_);
        return {ui_x, uj_y, ui_y, uj_x, (ui_y + uj_x) - (ui_x + uj_y)};
    };
    trace_.clear();
    const auto tags = std::as_const(frame).span(kAtom_tag);
    caller_tags_.assign(tags.data(), tags.data() + frame.nlocal());
    if (band_->size() == 2)
        even_ = true;
    for (BigInt r = 0; r < n_exchanges; ++r)
    {
        // The first propagation resolves evaluator selections. A failed
        // initialization must rebuild every replica from the corrected Frame.
        propagate_();
        built_ = true;
        internal::hremd_exchange_round(
            *band_, beta, even_, propose, [&] { return u01(exchange_rng_); },
            // MD setup refreshes the force, virial, energy components and
            // post-CSVR kinetic tensor without advancing either bath.
            [&](int slot, Frame& f) { programs_[slot]->run(f, 0); },
            [&](const Decision& d) {
                trace_.push_back(d);
                ++attempts_;
                if (d.accepted)
                {
                    ++accepts_;
                    std::swap(assignment_[d.left], assignment_[d.right]);
                }
            });
        even_ = !even_;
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
    const Frame& source = ordered.empty() ? band_->frame(0) : ordered.front().frame;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        std::copy_n(source.span(key).data(), frame.nlocal(), frame.span(key).data());
    std::copy_n(source.span(kAtom_image).data(), 3 * frame.nlocal(), frame.span(kAtom_image).data());
}

} // namespace ATV::cpu::path
