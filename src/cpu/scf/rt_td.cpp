#include "atomiverse/cpu/scf/rt_td.h"
#include "atomiverse/cpu/scf/internal/rt_dipoles.h"
#include "atomiverse/cpu/scf/internal/rt_propagator.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <cmath>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf
{
namespace
{
class Advance final : public Component
{
    internal::RTPropagator& rt_;
    const ATV::scf::internal::RTImpulse& impulse_;

  public:
    Advance(internal::RTPropagator& rt, const ATV::scf::internal::RTImpulse& impulse) : rt_(rt), impulse_(impulse) {}
    [[nodiscard]] std::string name() const override { return "rt_tdhf_advance"; }
    void launch(const LaunchContext& /*ctx*/) override
    {
        if (impulse_.frozen)
        {
            for (std::size_t j = 0; j < rt_.q.shape()[1]; ++j)
            {
                for (std::size_t i = 0; i < rt_.q.shape()[0]; ++i)
                    rt_.q(i, j) *= rt_.h(i, i);
            }
            rt_.density(rt_.q);
        }
        else
        {
            rt_.midpoint(impulse_.dt);
        }
    }
};

class Observe final : public Component
{
    internal::RTPropagator& rt_;
    const internal::IntegralView& ints_;
    std::array<double, 3> nuclear_{};
    ATV::scf::RTTrajectory& trace_;
    std::size_t index_ = 0;

  public:
    Observe(internal::RTPropagator& rt, const internal::IntegralView& ints, ATV::scf::RTTrajectory& trace,
            const std::array<double, 3>& nuclear)
        : rt_(rt), ints_(ints), nuclear_(nuclear), trace_(trace)
    {
    }
    [[nodiscard]] std::string name() const override { return "rt_tdhf_observe"; }
    void record() { rt_.sample(trace_.samples[index_++], ints_.S, nuclear_); }
    void launch(const LaunchContext& /*ctx*/) override { record(); }
};

class Propagation final : public cpu::Driver<ATV::scf::Phase>
{
    bool uses_electronic_frame() const override { return true; }
    void validate_components() const override {}

  public:
    void run(Frame& frame, Advance& advance, Observe& observe, BigInt steps)
    {
        on(ATV::scf::Phase::density).add_ref(advance);
        on(ATV::scf::Phase::check).add_ref(observe);
        set_serial_on_replica();
        build();
        setup_pass(frame);
        try
        {
            for (BigInt i = 0; i < steps; ++i)
                step_once(i);
        }
        catch (...)
        {
            teardown_pass();
            throw;
        }
        teardown_pass();
    }
};
} // namespace

RTTDHF::RTTDHF(RHF& reference, double timestep, BigInt steps, std::array<double, 3> kick, bool frozen, BigInt stride)
    : reference_(reference), impulse_(timestep, steps, kick, frozen, stride)
{
}

ATV::scf::RTTrajectory RTTDHF::run(Frame& frame) const
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [this](Frame& native) { return run(native); });
    if (reference_.level_shift() != 0 || reference_.periodic() || reference_.density_fitting() != RI::None ||
        reference_.coulomb() != Coulomb::Direct || reference_.x2c() || !reference_.ghost_atoms().empty() ||
        reference_.external_field() != std::array<double, 3>{})
    {
        throw std::invalid_argument("RTTDHF requires unshifted, field-free, "
                                    "nonrelativistic molecular RHF with "
                                    "exact J/K and no ghost atoms");
    }
    {
        // A residual orbital gradient drives motion even without a kick.
        struct RestoreResidual
        {
            RestoreResidual(RHF& method, std::optional<double> value) : rhf(method), saved(value) {}
            RestoreResidual(const RestoreResidual&) = delete;
            RestoreResidual& operator=(const RestoreResidual&) = delete;
            ~RestoreResidual() { rhf.set_convergence(rhf.tol(), saved, rhf.density_tol()); }
            RHF& rhf;
            std::optional<double> saved;
        };
        const RestoreResidual restore{reference_, reference_.residual_};
        reference_.set_convergence(reference_.tol(),
                                   std::min(reference_.residual_tol(), ATV::scf::internal::RTImpulse::gradient_limit),
                                   reference_.density_tol());
        reference_.calc_energy(frame);
    }
    if (!reference_.has_result() || !reference_.converged())
        throw std::runtime_error("RTTDHF requires converged RHF");
    const auto ints = reference_.integral_view_();
    const auto& det = reference_.determinant();
    constexpr auto spin = SlaterDeterminant::Spin::alpha;
    const auto& c = det.coefficients(spin);
    const auto& occ = det.occupations(spin);
    const auto& eps = det.orbital_energies(spin);
    const int no = ints.n_occ();
    if (!ints.embed_charges.empty() || ints.solvent_eps > 0 || ints.has_ecp || no <= 0 ||
        no > static_cast<int>(occ.size()) || 2 * no != ints.n_electrons)
        throw std::invalid_argument("RTTDHF requires an all-electron closed shell in vacuum");
    for (std::size_t i = 0; i < occ.size(); ++i)
    {
        if (occ(i) != (i < static_cast<std::size_t>(no) ? 1. : 0.))
            throw std::invalid_argument("RTTDHF requires integral Aufbau occupations");
    }

    const auto* cache = impulse_.frozen ? nullptr : reference_.post_hf_coulomb_cache_();
    const double cart = ints.n_ao_cart();
    const auto& snapshots = impulse_.snapshots;
    // eri_to_spherical retains the Cartesian input and several intermediate
    // tensors during the four-index transformation. Bound each by cart^4.
    const double eri_bytes = ints.ERI.size() ? ints.ERI.size() * sizeof(double)
                             : impulse_.frozen || cache
                                 ? 0.
                                 : (ints.spherical() ? 6. : 1.) * sizeof(double) * std::pow(cart, 4);
    internal::RTPropagator::require_memory(ints.n_basis, snapshots, eri_bytes, cache, reference_.max_memory_mb());
    ATV::scf::RTTrajectory trace{ints.n_basis, {}};
    snapshots.prepare(trace, impulse_.dt);

    xt::xtensor<double, 4> eri;
    if (!impulse_.frozen && !ints.ERI.size() && !cache)
        eri = ints.eri_working();
    internal::RTPropagator rt(c, no, ints.Hcore, ints.ERI.size() ? ints.ERI : eri, cache);
    const internal::RTDipoles dipoles(ints.atoms, ints.shells, ints.c2s);
    rt.h.fill(0.);
    for (int a = 0; a < 3; ++a)
    {
        const RealMatrix temp = xt::linalg::dot(dipoles.position[a], c);
        rt.position[a] = xt::linalg::dot(xt::transpose(c), temp);
        rt.h += impulse_.kick[a] * rt.position[a];
    }
    Observe observe(rt, ints, trace, dipoles.nuclear);
    observe.record();
    rt.action(rt.h, 1., rt.q);
    rt.density(rt.q);
    observe.record();
    if (impulse_.frozen)
    {
        rt.h.fill(0.);
        for (std::size_t i = 0; i < eps.size(); ++i)
            rt.h(i, i) = std::polar(1., -eps(i) * impulse_.dt);
    }
    Advance advance(rt, impulse_);
    Propagation{}.run(frame, advance, observe, snapshots.steps);
    return trace;
}
} // namespace ATV::cpu::scf
