#include "atomiverse/cpu/path/rpmd.h"
#include "atomiverse/core/path/internal/pimd.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/internal/rpmd_contraction.h"
#include "atomiverse/cpu/path/internal/rpmd_modes.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/units/frame.h"
#include <numeric>

namespace ATV::cpu::path {
namespace {
constexpr std::array position{kAtom_x, kAtom_y, kAtom_z};
constexpr std::array velocity{kAtom_vx, kAtom_vy, kAtom_vz};
constexpr std::array force{kAtom_fx, kAtom_fy, kAtom_fz};
class BeadPass final : public Evaluate {
    // Runtime can wrap positions at a neighbor rebuild. Keep the cyclic
    // springs on continuous coordinates even when just one bead crosses.
    std::optional<Frame> cell_;
    Frame& bead_;

  public:
    explicit BeadPass(Frame& bead) : bead_(bead) {}
    void start(bool periodic_pair) {
        build();
        if (periodic_pair)
            cell_.emplace(bead_);
        setup_pass(cell_ ? *cell_ : bead_);
    }
    using Evaluate::teardown_pass;
    void evaluate(BigInt step) {
        if (cell_)
            for (auto key : position)
                std::copy_n(bead_.span(key).data(), bead_.nlocal(),
                            cell_->span(key).data());
        EvaluationTransaction::Scope history(
            backend_->evaluation_transaction());
        step_once(step);
        history.accept();
        if (cell_) {
            for (auto key : force)
                std::copy_n(cell_->span(key).data(), bead_.nlocal(),
                            bead_.span(key).data());
            bead_.meta.get(kEnergy) = cell_->meta.get(kEnergy);
        }
    }
};
bool fixed_input(std::string_view block, const ColumnRef& col) {
    return FrameInputSnapshot::state_input(block, col)
           && !(block == "atoms"
                && (col.key == "image" || col.key == "x" || col.key == "y"
                    || col.key == "z" || col.key == "vx" || col.key == "vy"
                    || col.key == "vz"));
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
void Rpmd::check_bonds(const std::vector<double>& K,
                       const std::vector<double>& r0) const {
    if (owner_ || trap_ || cutoff_ || K.empty() || K.size() != r0.size())
        throw std::invalid_argument(
            "Rpmd: supply matching bond tables before run without a trap");
    for (const auto* table : {&K, &r0})
        for (double x : *table)
            if (!std::isfinite(x) || x < 0)
                throw std::invalid_argument("Rpmd: invalid bond parameter");
}
void Rpmd::set_slow_evaluator(std::vector<double> K, std::vector<double> r0,
                              int contracted_beads) {
    check_bonds(K, r0);
    if (contracted_)
        throw std::invalid_argument("Rpmd: only one slow group is supported");
    internal::RpmdContraction::validate(p_, contracted_beads);
    contracted_ = contracted_beads;
    slow_K_ = std::move(K);
    slow_r0_ = std::move(r0);
}
void Rpmd::set_evaluator(std::vector<double> K, std::vector<double> r0) {
    check_bonds(K, r0);
    K_ = std::move(K);
    r0_ = std::move(r0);
}
void Rpmd::set_evaluator(double epsilon, double sigma, double cutoff,
                         bool shift) {
    if (owner_ || trap_ || contracted_ || !K_.empty()
        || !(epsilon >= 0 && sigma > 0 && cutoff > 0) || !std::isfinite(epsilon)
        || !std::isfinite(sigma) || !std::isfinite(cutoff))
        throw std::invalid_argument("Rpmd: supply valid LJ parameters before "
                                    "run without bonds or a trap");
    epsilon_ = epsilon;
    sigma_ = sigma;
    cutoff_ = cutoff;
    shift_ = shift;
}
void Rpmd::initialize(std::vector<Frame> frames, bool infer_images) {
    if (owner_ || frames.size() != size_t(p_))
        throw std::invalid_argument(
            "Rpmd: supply one initial Frame per bead before run");
    infer_images_ = infer_images;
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
    const auto axes = frame.box.periodic();
    const bool periodic = axes != std::array<bool, 3>{};
    if (periodic && !frame.box.is_orthorhombic())
        throw std::invalid_argument("Rpmd: use an orthorhombic periodic box");
    auto validate = [&](const Frame& f) {
        if (units::has_frame_units(f))
            units::require_frame_units(f, units_.style);
        for (int d = 0; d < 3; ++d) {
            if (cutoff_
                && (!f.box.periodic()[d] || f.box.length(d) <= 2 * cutoff_))
                throw std::invalid_argument(
                    "Rpmd: supply a periodic orthorhombic box wider than twice "
                    "the cutoff");
            if (f.box.periodic()[d] && (trap_ || contracted_ || !K_.empty()))
                throw std::invalid_argument(
                    "Rpmd: use a nonperiodic Frame for traps or bonds");
        }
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
            if (periodic && n > 1
                && !f.restore_import_order(frame.span(kAtom_tag).data(), n))
                throw std::invalid_argument(
                    "Rpmd: match unique tags on all beads");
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
    // Only the force evaluator sees wrapped positions during propagation.
    // At run boundaries Frame images carry the exact lift, including long links.
    if (periodic) {
        const bool infer = !owner_ && !initial_.empty() && infer_images_;
        for (int b = 0; b < p_; ++b) {
            auto& f = band_->frame(b);
            auto image = f.span(kAtom_image);
            for (int d = 0; d < 3; ++d) {
                if (!axes[d])
                    continue;
                auto q = f.span(position[d]);
                const double length = f.box.length(d);
                auto prev = band_->frame(b ? b - 1 : 0).span(position[d]);
                auto first = band_->frame(0).span(position[d]);
                for (int i = 0; i < n; ++i) {
                    auto& offset = image[3 * i + d];
                    if (infer) {
                        double delta = std::remainder(q[i] - prev[i], length);
                        if (std::abs(delta) == length / 2
                            || (b == p_ - 1
                                && std::abs(prev[i] + delta - first[i])
                                       >= length / 2))
                            throw std::invalid_argument(
                                "Rpmd: ambiguous or winding ring requires "
                                "explicit images");
                        q[i] = prev[i] + delta;
                    } else {
                        q[i] += length * offset;
                    }
                    offset = 0;
                }
            }
        }
    }
    const auto system = units::for_frame(units_, frame);
    const double scale = system.kinetic_energy.scale();
    const double omega2 =
        p_ * ATV::path::internal::pimd_spring(temperature_, p_, 1., system)
        / scale;
    std::vector<std::unique_ptr<BeadPass>> passes;
    if (!K_.empty() || cutoff_) {
        for (int b = 0; b < p_; ++b) {
            auto& pass = passes.emplace_back(
                std::make_unique<BeadPass>(band_->frame(b)));
            pass->set_units(system.name());
            if (cutoff_) {
                pass->set_neighbor(
                    md::NeighborList<>{cutoff_, .3 * sigma_}.set_atom_sort(
                        0, 0, false));
                pass->set_evaluator(
                    PairLJCut{epsilon_, sigma_, cutoff_}.set_energy_shift(
                        shift_));
            } else
                pass->set_evaluator(BondHarmonic{K_, r0_});
            pass->start(cutoff_ > 0);
            if (!owner_)
                pass->evaluate(0);
        }
    }
    std::optional<internal::RpmdContraction> contraction;
    std::vector<std::unique_ptr<BeadPass>> slow;
    const bool interacting = !passes.empty() || contracted_;
    auto refresh_slow = [&](BigInt step) {
        double energy = 0;
        for (int a = 0; a < contracted_; ++a) {
            slow[a]->evaluate(step);
            energy += contraction->copy(a).meta.get(kEnergy);
        }
        contraction->expand(!passes.empty());
        for (int b = 0; b < p_; ++b) {
            auto& e = band_->frame(b).meta.get(kEnergy);
            e = (passes.empty() ? 0 : e) + energy / contracted_;
        }
    };
    if (contracted_) {
        contraction.emplace(*band_, contracted_);
        contraction->project();
        for (int a = 0; a < contracted_; ++a) {
            auto& pass = slow.emplace_back(
                std::make_unique<BeadPass>(contraction->copy(a)));
            pass->set_units(system.name());
            pass->set_evaluator(BondHarmonic{slow_K_, slow_r0_});
            pass->start(false);
        }
        if (!owner_)
            refresh_slow(0);
    }
    if (steps) {
        internal::RpmdModes modes(*band_, std::sqrt(omega2),
                                  !interacting ? dt_ * steps : dt_, trap_,
                                  scale);
        if (!interacting)
            modes.advance(0);
        else
            for (BigInt step = 0; step < steps; ++step) {
                modes.advance(dt_ / 2);
                if (contracted_) {
                    for (auto& pass : passes)
                        pass->evaluate(steps_ + step + 1);
                    contraction->project();
                    refresh_slow(steps_ + step + 1);
                }
                std::exception_ptr failure;
#if defined(_OPENMP) && !defined(ATV_HAS_MPI)
#pragma omp parallel for schedule(static) if (cutoff_                          \
                                                  && size_t(n) * p_ >= 16384)
#endif
                for (int b = 0; b < p_; ++b) {
                    try {
                        if (!contracted_)
                            passes[b]->evaluate(steps_ + step + 1);
                        auto& f = band_->frame(b);
                        auto mass = f.span(kAtom_mass);
                        for (int d = 0; d < 3; ++d) {
                            auto v = f.span(velocity[d]);
                            auto g = f.span(force[d]);
                            for (int i = 0; i < n; ++i)
                                v[i] += dt_ * g[i] / (2 * scale * mass[i]);
                        }
                    } catch (...) {
#ifdef _OPENMP
#pragma omp critical(rpmd_error)
#endif
                        if (!failure)
                            failure = std::current_exception();
                    }
                }
                if (failure)
                    std::rethrow_exception(failure);
            }
    }
    for (auto& pass : passes)
        pass->teardown_pass();
    for (auto& pass : slow)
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
            if (!interacting && d == 0)
                energy = 0;
            for (int i = 0; i < n; ++i) {
                if (!interacting) {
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
    if (periodic) {
        for (int b = 0; b <= p_; ++b) {
            auto& f = b == p_ ? frame : band_->frame(b);
            auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
            auto images = f.span(kAtom_image);
            std::fill_n(images.data(), 3 * n, 0);
            for (int i = 0; i < n; ++i) {
                double px = x[i], py = y[i], pz = z[i];
                f.box.wrap_into(px, py, pz, images.data() + 3 * i);
                x[i] = px;
                y[i] = py;
                z[i] = pz;
            }
        }
    }
    frame.meta.get(kEnergy) = potential_ / p_;
    steps_ += steps;
    owner_ = &frame;
    initial_.clear();
    written_.capture(frame, FrameInputSnapshot::state_input);
}
} // namespace ATV::cpu::path
