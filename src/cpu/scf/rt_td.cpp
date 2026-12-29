#include "atomiverse/cpu/scf/rt_td.h"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/scf/internal/rt_dipoles.h"
#include "atomiverse/cpu/scf/internal/rt_propagator.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <cmath>
#include <tuple>
#include <type_traits>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf
{
namespace
{
void require_aufbau(const internal::IntegralView& ints, const SlaterDeterminant& det)
{
    using Spin = SlaterDeterminant::Spin;
    if (!ints.embed_charges.empty() || ints.solvent_eps > 0 || ints.has_ecp || ints.n_electrons <= 0 ||
        det.n_electrons_total() != ints.n_electrons)
        throw std::invalid_argument("RTTDHF requires an all-electron HF reference in vacuum");
    for (auto spin : {Spin::alpha, Spin::beta})
    {
        const auto& occ = det.occupations(spin);
        const auto no = static_cast<std::size_t>(det.n_electrons(spin));
        if (no > occ.size())
            throw std::invalid_argument("RTTDHF has too few orbitals for the spin population");
        for (std::size_t i = 0; i < occ.size(); ++i)
        {
            if (occ(i) != (i < no ? 1. : 0.))
                throw std::invalid_argument("RTTDHF requires integral Aufbau occupations");
        }
    }
}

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
            for (auto& spin : rt_.channels)
            {
                for (std::size_t j = 0; j < spin.q.shape()[1]; ++j)
                {
                    for (std::size_t i = 0; i < spin.q.shape()[0]; ++i)
                        spin.q(i, j) *= spin.h(i, i);
                }
                spin.density(spin.q);
            }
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
    : reference_(&reference), impulse_(timestep, steps, kick, frozen, stride)
{
}

RTTDHF::RTTDHF(UHF& reference, double timestep, BigInt steps, std::array<double, 3> kick, bool frozen, BigInt stride)
    : reference_(&reference), impulse_(timestep, steps, kick, frozen, stride)
{
}

ATV::scf::RTTrajectory RTTDHF::run(Frame& frame) const
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [this](Frame& native) { return run(native); });
    const auto prepare = [&]<class Method>(Method* hf) {
        if constexpr (std::is_same_v<Method, RHF>)
        {
            if (hf->periodic())
                throw std::invalid_argument("RTTDHF requires a molecular reference");
        }
        if (hf->level_shift() != 0 || hf->density_fitting() != RI::None || hf->coulomb() != Coulomb::Direct ||
            hf->x2c() || !hf->ghost_atoms().empty() || hf->external_field() != std::array<double, 3>{})
        {
            throw std::invalid_argument("RTTDHF requires unshifted, field-free, "
                                        "nonrelativistic molecular HF with exact J/K and no ghost atoms");
        }
        // A residual orbital gradient drives motion even without a kick.
        const auto set_residual = [hf](std::optional<double> value) {
            if constexpr (std::is_same_v<Method, RHF>)
            {
                hf->set_convergence(hf->tol(), value, hf->density_tol());
            }
            else
            {
                hf->set_convergence(hf->tol(), value);
            }
        };
        const ATV::detail::ScopeExit restore([&, saved = hf->residual_] { set_residual(saved); });
        set_residual(std::min(hf->residual_tol(), ATV::scf::internal::RTImpulse::gradient_limit));
        hf->calc_energy(frame);
        if (!hf->has_result() || !hf->converged())
            throw std::runtime_error("RTTDHF requires converged HF");
        const auto& det = hf->determinant();
        if constexpr (std::is_same_v<Method, UHF>)
        {
            if (det.restricted() || det.n_electrons(SlaterDeterminant::Spin::alpha) != hf->n_alpha() ||
                det.n_electrons(SlaterDeterminant::Spin::beta) != hf->n_beta())
                throw std::invalid_argument("RTTDHF requires matching UHF spin counts");
        }
        return std::tuple{hf->integral_view_(), &det, hf->post_hf_coulomb_cache_(), hf->max_memory_mb()};
    };
    const auto [ints, determinant, cache, budget] = std::visit(prepare, reference_);
    const auto& det = *determinant;
    using Spin = SlaterDeterminant::Spin;
    require_aufbau(ints, det);

    const double cart = ints.n_ao_cart();
    const auto& snapshots = impulse_.snapshots;
    // eri_to_spherical retains the Cartesian input and several intermediate
    // tensors during the four-index transformation. Bound each by cart^4.
    const double eri_bytes = ints.ERI.size() ? ints.ERI.size() * sizeof(double)
                             : impulse_.frozen || cache
                                 ? 0.
                                 : (ints.spherical() ? 6. : 1.) * sizeof(double) * std::pow(cart, 4);
    internal::RTPropagator::require_memory(ints.n_basis, snapshots, eri_bytes, cache, budget, !det.restricted(),
                                           impulse_.frozen);
    ATV::scf::RTTrajectory trace{ints.n_basis, {}};
    snapshots.prepare(trace, impulse_.dt);

    xt::xtensor<double, 4> eri;
    if (!impulse_.frozen && !ints.ERI.size() && !cache)
        eri = ints.eri_working();
    internal::RTPropagator rt(det, ints.Hcore, ints.ERI.size() ? ints.ERI : eri, impulse_.frozen ? nullptr : cache);
    const internal::RTDipoles dipoles(ints.atoms, ints.shells, ints.c2s);
    for (std::size_t a = 0; a < rt.channels.size(); ++a)
    {
        auto& spin = rt.channels[a];
        const auto& c = det.coefficients(a == 0 ? Spin::alpha : Spin::beta);
        spin.h.fill(0.);
        for (int axis = 0; axis < 3; ++axis)
        {
            const RealMatrix temp = xt::linalg::dot(dipoles.position[axis], c);
            spin.position[axis] = xt::linalg::dot(xt::transpose(c), temp);
            spin.h += impulse_.kick[axis] * spin.position[axis];
        }
    }
    Observe observe(rt, ints, trace, dipoles.nuclear);
    observe.record();
    for (std::size_t a = 0; a < rt.channels.size(); ++a)
    {
        auto& spin = rt.channels[a];
        spin.action(spin.h, 1., spin.q);
        spin.density(spin.q);
        if (impulse_.frozen)
        {
            const auto& eps = det.orbital_energies(a == 0 ? Spin::alpha : Spin::beta);
            spin.h.fill(0.);
            for (std::size_t i = 0; i < eps.size(); ++i)
                spin.h(i, i) = std::polar(1., -eps(i) * impulse_.dt);
        }
    }
    observe.record();
    Advance advance(rt, impulse_);
    Propagation{}.run(frame, advance, observe, snapshots.steps);
    return trace;
}
} // namespace ATV::cpu::scf
