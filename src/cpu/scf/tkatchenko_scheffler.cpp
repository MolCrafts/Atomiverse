#include "atomiverse/cpu/scf/tkatchenko_scheffler.h"
#include "atomiverse/core/dispersion/internal/ts.h"
#include "atomiverse/core/dispersion/internal/ts_tables.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/scf/internal/cphf_pack.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/ts_grid.h"
#include "atomiverse/cpu/scf/internal/ts_host.h"
#include "atomiverse/cpu/scf/internal/ts_rks_response.h"
#include "atomiverse/cpu/scf/nuclear_hessian.h"
#include "atomiverse/cpu/scf/rks.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace ATV::cpu::scf
{
namespace
{
using ATV::dispersion::internal::TsAtom;
using ATV::dispersion::internal::TsPair;
constexpr std::array species{1, 6, 8};
constexpr auto free_atoms = [] {
    std::array<TsAtom, species.size()> result{};
    for (size_t i = 0; i < species.size(); ++i)
    {
        const auto& row = ATV::dispersion::internal::kTsFreeAtom[species[i] - 1];
        result[i] = {row[0], row[1], row[2]};
    }
    return result;
}();
constexpr auto free_pairs = [] {
    std::array<std::array<double, species.size()>, species.size()> result{};
    for (size_t i = 0; i < species.size(); ++i)
    {
        for (size_t j = 0; j < species.size(); ++j)
            result[i][j] = free_atoms[i].combine(free_atoms[j]);
    }
    return result;
}();

// Include even opposite corners of the bounding box after rounding in storage precision.
double molecular_reach(const Frame& frame)
{
    double diagonal = 0;
    for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        const auto column = frame.span(key);
        double lo = column[0];
        double hi = lo;
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            const double x = column[i];
            if (!std::isfinite(x))
                throw std::invalid_argument("TS requires finite coordinates");
            lo = std::min(lo, x);
            hi = std::max(hi, x);
        }
        diagonal = std::hypot(diagonal, hi - lo);
    }
    const double reach = std::max(1., diagonal) * (1 + 16 * std::numeric_limits<StorageReal>::epsilon());
    if (!std::isfinite(reach * reach))
        throw std::invalid_argument("TS molecular extent is too large");
    return reach;
}
} // namespace

TkatchenkoScheffler::TkatchenkoScheffler(RHF& hf, double sr, double damping)
    : reference_(&hf), sr_(sr), damping_(damping)
{
    internal::validate_ts_damping(sr, damping);
}

TkatchenkoScheffler::TkatchenkoScheffler(RKS& ks, double sr, double damping)
    : reference_(&ks), sr_(sr), damping_(damping)
{
    internal::validate_ts_damping(sr, damping);
}

const TkatchenkoScheffler::Correction& TkatchenkoScheffler::correction() const
{
    if (!correction_)
        throw std::logic_error("TS requires a successful calc_forces or calc_energy call");
    return *correction_;
}

template <class Method>
void TkatchenkoScheffler::validate_reference(const Method& method, const Frame& frame, std::span<std::size_t> index)
{
    if constexpr (std::is_same_v<Method, RKS>)
    {
        if (method.xc() != xc::XCType::PBE || method.grid_level() != GridLevel::Fine || method.charge() != 0 ||
            method.exact_exchange() || method.vv10() || method.coulomb() != Coulomb::Direct ||
            method.mom() != MomStyle::Off)
            throw std::invalid_argument("TS requires neutral PBE RKS with conventional Coulomb and the Fine grid");
    }
    else if (method.periodic())
    {
        throw std::invalid_argument("TS requires isolated RHF");
    }
    const int n = frame.nlocal();
    if (n < 1 || frame.nghost() || frame.box.volume() != 0 || method.basis() != BasisSet::STO3G ||
        method.density_fitting() != RI::None || method.x2c() || method.dispersion() || !method.ghost_atoms().empty() ||
        !method.ecp().empty() || !method.point_charges().empty() ||
        method.external_field() != std::array<double, 3>{} || method.solvent_eps_ != 0)
        throw std::invalid_argument("TS requires isolated vacuum STO-3G without other corrections");
    const auto z = frame.span(kAtom_atomic_number);
    for (int a = 0; a < n; ++a)
    {
        const auto* it = std::ranges::find(species, z[a]);
        if (it == species.end())
            throw std::invalid_argument("Molecular TS requires H, C or O");
        if (!index.empty())
            index[a] = it - species.begin();
    }
    if constexpr (std::is_same_v<Method, RKS>)
    {
        // H is the only supported species with odd nuclear charge.
        if (std::count(z.data(), z.data() + n, 1) % 2 != 0)
            throw std::invalid_argument("TS requires a closed-shell RKS reference");
    }
}

std::vector<double> TkatchenkoScheffler::calc_volumes(Frame& frame)
{
    if (!std::holds_alternative<RHF*>(reference_))
        throw std::invalid_argument("TS calc_volumes requires RHF");
    auto& hf = *std::get<RHF*>(reference_);
    validate_reference(hf, frame);
    hf.calc_energy(frame);
    if (!hf.converged() || !hf.has_result())
        throw std::runtime_error("Hirshfeld volumes require a converged RHF density");
    const auto density = hf.determinant().density_total();
    return internal::TsGrid(hf.integral_view_(), density).volumes();
}

template <bool forces, class Method>
auto TkatchenkoScheffler::calculate_(Method& method, Frame& frame)
{
    const int n = frame.nlocal();
    std::vector<std::size_t> index(n);
    validate_reference(method, frame, index);
    const double reach = molecular_reach(frame);
    NeighborList<> neighbor(reach, 0.);
    FramePairs snapshot(frame, neighbor);
    const NearestPairs pairs(snapshot.context(), NeighborListMode::Full, reach, "Molecular TS");
    for (int i = 0; i < n; ++i)
    {
        pairs.for_each(i, [](int, double, double, double, double r2) {
            if (!(r2 > 0))
                throw std::invalid_argument("TS requires distinct centres");
        });
    }

    auto result = [&] {
        if constexpr (forces)
        {
            return method.calc_forces(frame);
        }
        else
        {
            return method.calc_energy(static_cast<const Frame&>(frame));
        }
    }();
    if (!method.converged() || !method.has_result())
        throw std::runtime_error("TS requires a converged SCF reference");
    const auto pack = method.integral_view_();
    if constexpr (forces)
        check_hessian_preconditions("TkatchenkoScheffler::calc_forces", method.converged(), method.stop_reason(), pack);
    const auto& det = method.determinant();
    const auto density = det.density_total();
    const internal::TsGrid grid(pack, density);
    const auto v = grid.volumes();
    Correction ts;
    ts.grid_points = grid.size();
    auto& atoms = ts.atoms;
    atoms.reserve(n);
    for (int a = 0; a < n; ++a)
    {
        const auto scaled = free_atoms[index[a]].scaled(v[a]);
        atoms.push_back({v[a], scaled.alpha, scaled.c6, scaled.radius, 0});
    }
    double energy = 0;
    RealMatrix grad;
    if constexpr (forces)
        grad = xt::zeros<double>({n, 3});
    for (int a = 0; a < n; ++a)
    {
        pairs.for_each(a, [&](int b, double, double, double, double) {
            if (b >= a)
                return;
            double delta[3];
            for (int k = 0; k < 3; ++k)
                delta[k] = pack.atoms[a].pos[k] - pack.atoms[b].pos[k];
            const double r = std::hypot(delta[0], delta[1], delta[2]);
            const TsPair pair{free_pairs[index[a]][index[b]], sr_, damping_};
            const auto term = pair.evaluate(r, v[a], v[b], atoms[a].radius, atoms[b].radius);
            energy += term.energy;
            atoms[a].adjoint += term.dva;
            atoms[b].adjoint += term.dvb;
            if constexpr (forces)
            {
                for (int k = 0; k < 3; ++k)
                {
                    grad(a, k) += term.dr * delta[k] / r;
                    grad(b, k) -= term.dr * delta[k] / r;
                }
            }
        });
    }
    if constexpr (!forces)
    {
        result.energy_ha += energy;
        ts.total.energy = energy * units::kHartreeInEv;
        frame.meta.get(kEnergy) = frame.meta.get(kEnergyElectronic) = result.energy_ha * units::kHartreeInEv;
    }
    else
    {
        ts.fixed_forces = -grad;
        std::vector<double> lambda(n);
        std::ranges::transform(atoms, lambda.begin(), &Atom::adjoint);
        const auto potential = grid.reverse(lambda, grad);
        if constexpr (std::is_same_v<Method, RKS>)
        {
            grad += internal::TsRksResponse(det, pack).contract_density_response(frame, method, potential);
        }
        else
        {
            // RHF nuclear skeleton and overlap response as in Hessian<RHF>::run.
            xt::xtensor<double, 4> rebuilt;
            if (!pack.ERI.size())
                rebuilt = pack.eri_working();
            const auto& eri = pack.ERI.size() ? pack.ERI : rebuilt;
            const internal::OrbitalHessian oh{det, eri};
            const IntegralDerivPack derivatives{pack};
            xt::xtensor<double, 4> df = derivatives.dT + derivatives.dV;
            accumulate_two_electron_fock_derivative(df, pack, density);
            internal::CphfPack cphf{det, oh, pack, eri, derivatives.dS, df};
            grad += cphf.contract_density_response(potential);
        }
        ts.total = GradientResult{FromHartreeBohr{}, grad, energy};
        internal::apply_ts_correction(frame, result, ts.total);
    }
    correction_ = std::move(ts);
    return result;
}

ATV::electronic::EnergyResult TkatchenkoScheffler::calc_energy(Frame& frame)
{
    if (!std::holds_alternative<RKS*>(reference_))
        throw std::invalid_argument("TS calc_energy requires RKS");
    auto& ks = *std::get<RKS*>(reference_);
    correction_.reset();
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& f) { return calculate_<false>(ks, f); });
    return calculate_<false>(ks, frame);
}

GradientResult TkatchenkoScheffler::calc_forces(Frame& frame)
{
    const bool rks = std::holds_alternative<RKS*>(reference_);
    if (rks)
        correction_.reset();
    const auto compute = [&](Frame& f) {
        return std::visit([&](auto* method) { return calculate_<true>(*method, f); }, reference_);
    };
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", compute);
    if (!rks)
        return compute(frame);

    // RKS publishes bare forces and moments before the density response can fail.
    Frame work(frame);
    auto result = compute(work);
    units::publish_electronic_results(work, frame);
    return result;
}
} // namespace ATV::cpu::scf
