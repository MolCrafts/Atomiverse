#include "atomiverse/cpu/scf/rt_td.h"
#include "atomiverse/cpu/scf/internal/one_electron.h"
#include "atomiverse/cpu/scf/internal/rt_propagator.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/units/frame.h"
#include <cmath>
#include <limits>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf {
namespace {
class Advance final : public Component {
    internal::RTPropagator& rt_;
    double dt_;
    bool frozen_;

  public:
    Advance(internal::RTPropagator& rt, double dt, bool frozen)
        : rt_(rt), dt_(dt), frozen_(frozen) {}
    std::string name() const override { return "rt_tdhf_advance"; }
    void launch(const LaunchContext&) override {
        if (frozen_) {
            rt_.action(rt_.h, dt_, rt_.q);
            rt_.density(rt_.q);
        } else
            rt_.midpoint(dt_);
    }
};

class Observe final : public Component {
    internal::RTPropagator& rt_;
    const internal::IntegralView& ints_;
    std::array<double, 3> nuclear_{};
    ATV::scf::RTTrajectory& trace_;
    std::size_t index_ = 0;

  public:
    Observe(internal::RTPropagator& rt, const internal::IntegralView& ints,
            ATV::scf::RTTrajectory& trace)
        : rt_(rt), ints_(ints), trace_(trace) {
        for (const auto& atom : ints.atoms)
            for (int a = 0; a < 3; ++a)
                nuclear_[a] += atom.Z * atom.pos[a];
    }
    std::string name() const override { return "rt_tdhf_observe"; }
    void record() { rt_.sample(trace_.samples[index_++], ints_.S, nuclear_); }
    void launch(const LaunchContext&) override { record(); }
};

class Propagation final : public cpu::Driver<ATV::scf::Phase> {
    bool uses_electronic_frame() const override { return true; }
    void validate_components() const override {}

  public:
    void run(Frame& frame, Advance& advance, Observe& observe, BigInt steps) {
        on(ATV::scf::Phase::density).add_ref(advance);
        on(ATV::scf::Phase::check).add_ref(observe);
        set_serial_on_replica();
        build();
        setup_pass(frame);
        try {
            for (BigInt i = 0; i < steps; ++i)
                step_once(i);
        } catch (...) {
            teardown_pass();
            throw;
        }
        teardown_pass();
    }
};
} // namespace

RTTDHF::RTTDHF(RHF& reference, double timestep, BigInt steps,
               std::array<double, 3> kick, bool frozen, BigInt stride)
    : reference_(reference), dt_(timestep), steps_(steps), kick_(kick),
      frozen_(frozen), stride_(stride) {
    if (!(dt_ > 0) || steps <= 0
        || steps > std::numeric_limits<BigInt>::max() - 2
        || !std::isfinite(dt_ * steps) || stride <= 0)
        throw std::invalid_argument("RTTDHF requires finite positive time, "
                                    "step count and snapshot stride");
    for (double field : kick)
        if (!std::isfinite(field))
            throw std::invalid_argument("RTTDHF requires a finite impulse");
}

ATV::scf::RTTrajectory RTTDHF::run(Frame& frame) const {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(
            frame, "electronic", [this](Frame& native) { return run(native); });
    if (reference_.periodic || reference_.ri != RI::None
        || reference_.coulomb != Coulomb::Direct || reference_.x2c
        || !reference_.ghost_atoms.empty()
        || reference_.external_field != std::array<double, 3>{})
        throw std::invalid_argument(
            "RTTDHF requires field-free, nonrelativistic molecular RHF with "
            "exact J/K and no ghost atoms");
    reference_.run(frame);
    if (!reference_.has_result() || !reference_.converged())
        throw std::runtime_error("RTTDHF requires converged RHF");
    const auto ints = reference_.integral_view_();
    const auto& det = reference_.determinant();
    constexpr auto spin = SlaterDeterminant::Spin::alpha;
    const auto& c = det.coefficients(spin);
    const auto& occ = det.occupations(spin);
    const auto& eps = det.orbital_energies(spin);
    const int no = ints.n_occ();
    if (!ints.embed_charges.empty() || ints.solvent_eps > 0 || ints.has_ecp
        || no <= 0 || no > static_cast<int>(occ.size())
        || 2 * no != ints.n_electrons)
        throw std::invalid_argument(
            "RTTDHF requires an all-electron closed shell in vacuum");
    for (std::size_t i = 0; i < occ.size(); ++i)
        if (occ(i) != (i < static_cast<std::size_t>(no) ? 1. : 0.))
            throw std::invalid_argument(
                "RTTDHF requires integral Aufbau occupations");

    const double n = ints.n_basis, cart = ints.n_ao_cart();
    const double snapshots = 3 + (steps_ - 1) / stride_;
    // eri_to_spherical retains the Cartesian input and several intermediate
    // tensors during the four-index transformation. Bound each by cart^4.
    const double eri_bytes =
        ints.ERI.size() ? ints.ERI.size() * sizeof(double)
        : frozen_
            ? 0.
            : (ints.spherical() ? 6. : 1.) * sizeof(double) * std::pow(cart, 4);
    const double bytes =
        (steps_ + 2.) * sizeof(ATV::scf::RTSample)
        + (snapshots + 24) * n * n * sizeof(std::complex<double>) + eri_bytes;
    if (!(bytes <= reference_.max_memory_mb * 1e6))
        throw std::length_error(
            "RTTDHF workspace and snapshots exceed RHF max_memory_mb");
    ATV::scf::RTTrajectory trace{ints.n_basis, {}};
    trace.samples.resize(steps_ + 2);
    for (BigInt i = 0; i <= steps_ + 1; ++i) {
        auto& sample = trace.samples[i];
        sample.time = i > 0 ? (i - 1) * dt_ : 0;
        if (i == 0 || i == steps_ + 1 || (i - 1) % stride_ == 0)
            sample.density.resize(ints.S.size());
    }

    xt::xtensor<double, 4> eri;
    if (!frozen_ && !ints.ERI.size())
        eri = ints.eri_working();
    internal::RTPropagator rt(c, no, ints.Hcore,
                              ints.ERI.size() ? ints.ERI : eri);
    const double origin[3] = {};
    const MultipoleIntegrals moments(
        ints.shells.data(), static_cast<int>(ints.shells.size()), origin);
    rt.h.fill(0.);
    for (int a = 0; a < 3; ++a) {
        auto r = moments.dipole(a);
        if (ints.spherical()) {
            const RealMatrix temp = xt::linalg::dot(r, ints.c2s);
            r = xt::linalg::dot(xt::transpose(ints.c2s), temp);
        }
        const RealMatrix temp = xt::linalg::dot(r, c);
        rt.position[a] = xt::linalg::dot(xt::transpose(c), temp);
        rt.h += kick_[a] * rt.position[a];
    }
    Observe observe(rt, ints, trace);
    observe.record();
    rt.action(rt.h, 1., rt.q);
    rt.density(rt.q);
    observe.record();
    if (frozen_) {
        rt.h.fill(0.);
        for (std::size_t i = 0; i < eps.size(); ++i)
            rt.h(i, i) = eps(i);
    }
    Advance advance(rt, dt_, frozen_);
    Propagation{}.run(frame, advance, observe, steps_);
    return trace;
}
} // namespace ATV::cpu::scf
