#include "atomiverse/cpu/path/rpmd.h"
#include "atomiverse/core/path/internal/pimd.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/path/internal/rpmd_modes.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/units/frame.h"
#include <numeric>

namespace ATV::cpu::path {
namespace {
class BondPass final : public Driver<ATV::evaluate::Phase> {
    void validate_components() const override {
        ATV::evaluate::internal::require_output(scan_pending_infra_(),
                                                throw_missing);
    }

  public:
    BondPass(const std::vector<double>& K, const std::vector<double>& r0,
             const units::UnitSystem& system) {
        set_units(system.name());
        on(ATV::evaluate::Phase::prepare).add(ZeroForces{}, -1000);
        on(ATV::evaluate::Phase::prepare).add(ZeroEnergy{}, -999);
        on(ATV::evaluate::Phase::prepare).add(ZeroStress{}, -998);
        set_evaluator(BondHarmonic{K, r0});
        build();
    }
    using Driver::setup_pass;
    using Driver::teardown_pass;
    void evaluate(BigInt step) {
        EvaluationTransaction::Scope history(
            backend_->evaluation_transaction());
        step_once(step);
        history.accept();
    }
};
constexpr std::array position{kAtom_x, kAtom_y, kAtom_z};
constexpr std::array velocity{kAtom_vx, kAtom_vy, kAtom_vz};
constexpr std::array force{kAtom_fx, kAtom_fy, kAtom_fz};
bool fixed_input(std::string_view block, const ColumnRef& col) {
    return FrameInputSnapshot::state_input(block, col)
           && !(block == "atoms"
                && (col.key == "x" || col.key == "y" || col.key == "z"
                    || col.key == "vx" || col.key == "vy" || col.key == "vz"));
}
} // namespace
Rpmd::Rpmd(int beads, double temperature, double dt, double trap,
           units::UnitSystem system)
    : p_(beads), temperature_(temperature), dt_(dt), trap_(trap),
      units_(system) {
    ATV::path::internal::validate_pimd(p_, temperature_, dt_, 1, trap_);
    if (p_ > std::numeric_limits<int>::max() / 3)
        throw std::invalid_argument("Rpmd: too many beads");
}
void Rpmd::set_evaluator(std::vector<double> K, std::vector<double> r0) {
    if (owner_ || trap_ || K.empty() || K.size() != r0.size())
        throw std::invalid_argument(
            "Rpmd: supply matching bond tables before run without a trap");
    for (const auto* table : {&K, &r0})
        for (double x : *table)
            if (!std::isfinite(x) || x < 0)
                throw std::invalid_argument("Rpmd: invalid bond parameter");
    K_ = std::move(K);
    r0_ = std::move(r0);
}
void Rpmd::initialize(std::vector<Frame> frames) {
    if (owner_ || frames.size() != size_t(p_))
        throw std::invalid_argument(
            "Rpmd: supply one initial Frame per bead before run");
    initial_ = std::move(frames);
}
const Frame& Rpmd::bead(int index) const {
    if (!owner_ || index < 0 || index >= p_)
        throw std::out_of_range("Rpmd: invalid bead or run not started");
    return band_->frame(index);
}
void Rpmd::run(Frame& frame, BigInt steps) {
    if (steps < 0 || steps > std::numeric_limits<BigInt>::max() - steps_)
        throw std::invalid_argument("Rpmd: invalid step count");
    if (owner_
        && (owner_ != &frame
            || written_.changes(frame, FrameInputSnapshot::state_input)
                   != InputChange::None))
        throw std::invalid_argument(
            "Rpmd: continue on the same unchanged Frame");
    const auto reference = units::reduced_reference(frame);
    if (owner_ && units::reduced_reference(band_->frame(0)) != reference)
        throw std::invalid_argument(
            "Rpmd: continue with unchanged LJ reference");
    int n = frame.nlocal();
    if (n <= 0)
        throw std::invalid_argument("Rpmd: supply atoms");
    auto validate = [&](const Frame& f) {
        if (units::has_frame_units(f))
            units::require_frame_units(f, units_.style);
        for (bool periodic : f.box.periodic())
            if (periodic)
                throw std::invalid_argument("Rpmd: use a nonperiodic Frame");
        const auto masses = f.span(kAtom_mass);
        for (int i = 0; i < n; ++i) {
            double m = masses[i];
            if (!(m > 0 && std::isfinite(m)))
                throw std::invalid_argument(
                    "Rpmd: supply positive finite masses");
        }
        for (auto key :
             {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz}) {
            auto values = f.span(key);
            for (int i = 0; i < n; ++i)
                if (!std::isfinite(values[i]))
                    throw std::invalid_argument(
                        "Rpmd: nonfinite initial state");
        }
    };
    validate(frame);
    if (!owner_) {
        FrameInputSnapshot fixed;
        fixed.capture(frame, fixed_input);
        for (auto& f : initial_) {
            if (fixed.changes(f, fixed_input) != InputChange::None)
                throw std::invalid_argument(
                    "Rpmd: match bead tags, masses, topology and box");
            validate(f);
            if (units::reduced_reference(f) != reference)
                throw std::invalid_argument(
                    "Rpmd: match the centroid LJ reference on every bead");
        }
        std::vector<double> ids(p_);
        std::iota(ids.begin(), ids.end(), 0.);
        band_ = std::make_unique<ReplicaSet>(
            frame, IdentityReplication(std::move(ids)));
        if (!initial_.empty())
            for (int b = 0; b < p_; ++b)
                band_->frame(b) = initial_[b];
    }
    const auto system = units::for_frame(units_, frame);
    const double scale = system.kinetic_energy.scale();
    const double omega2 =
        p_ * ATV::path::internal::pimd_spring(temperature_, p_, 1., system)
        / scale;
    std::vector<std::unique_ptr<BondPass>> passes;
    if (!K_.empty()) {
        for (int b = 0; b < p_; ++b) {
            auto& pass = passes.emplace_back(
                std::make_unique<BondPass>(K_, r0_, system));
            pass->setup_pass(band_->frame(b));
            if (!owner_)
                pass->evaluate(0);
        }
    }
    if (steps) {
        internal::RpmdModes modes(*band_, std::sqrt(omega2),
                                  passes.empty() ? dt_ * steps : dt_, trap_,
                                  scale);
        if (passes.empty())
            modes.advance(0);
        else
            for (BigInt step = 0; step < steps; ++step) {
                modes.advance(dt_ / 2);
                for (int b = 0; b < p_; ++b) {
                    passes[b]->evaluate(steps_ + step + 1);
                    auto& f = band_->frame(b);
                    auto mass = f.span(kAtom_mass);
                    for (int d = 0; d < 3; ++d) {
                        auto v = f.span(velocity[d]);
                        auto g = f.span(force[d]);
                        for (int i = 0; i < n; ++i)
                            v[i] += dt_ * g[i] / (2 * scale * mass[i]);
                    }
                }
            }
    }
    for (auto& pass : passes)
        pass->teardown_pass();
    potential_ = spring_ = kinetic_ = 0;
    auto mass = frame.span(kAtom_mass);
    for (int d = 0; d < 3; ++d) {
        auto x = frame.span(position[d]), v = frame.span(velocity[d]),
             g = frame.span(force[d]);
        std::fill_n(x.data(), n, 0);
        std::fill_n(v.data(), n, 0);
        std::fill_n(g.data(), n, 0);
        for (int b = 0; b < p_; ++b) {
            auto& f = band_->frame(b);
            auto q = f.span(position[d]), u = f.span(velocity[d]),
                 a = f.span(force[d]);
            auto prev = band_->frame((b + p_ - 1) % p_).span(position[d]);
            auto& energy = f.meta.get(kEnergy);
            if (passes.empty() && d == 0)
                energy = 0;
            for (int i = 0; i < n; ++i) {
                if (passes.empty()) {
                    a[i] = -trap_ * q[i];
                    energy += .5 * trap_ * q[i] * q[i];
                }
                double delta = q[i] - prev[i];
                spring_ += .5 * scale * mass[i] * omega2 * delta * delta;
                kinetic_ += .5 * scale * mass[i] * u[i] * u[i];
                x[i] += q[i] / p_;
                v[i] += u[i] / p_;
                g[i] += a[i] / p_;
            }
            if (d == 2)
                potential_ += energy;
        }
    }
    if (!std::isfinite(total_energy()))
        throw std::runtime_error("Rpmd: nonfinite Hamiltonian");
    frame.meta.get(kEnergy) = potential_ / p_;
    steps_ += steps;
    owner_ = &frame;
    initial_.clear();
    written_.capture(frame, FrameInputSnapshot::state_input);
}
} // namespace ATV::cpu::path
