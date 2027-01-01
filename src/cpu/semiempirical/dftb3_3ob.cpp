#include "dftb2_scc.h"
#include "dftb_molecular_rows.h"
#include "result_units.h"
#include "td_dftb.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_density.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"
#include "atomiverse/cpu/semiempirical/internal/scc_stages.h"
#include "atomiverse/cpu/semiempirical/scc_method.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>

namespace ATV::cpu::semiempirical
{
namespace
{
bool beyond_gamma(const std::vector<cpu::electronic::KPoint>& points)
{
    return points.size() != 1 || std::ranges::any_of(points.front().frac, [](double x) { return x != 0.; });
}
} // namespace

void DFTB3::set_third_order(DftbThirdOrder order)
{
    if (order != DftbThirdOrder::full && order != DftbThirdOrder::diagonal)
        throw std::invalid_argument("DFTB3: select full or diagonal third order");
    if (order == DftbThirdOrder::diagonal && sk_set_ != DftbSkSet::ThreeOb)
        throw std::invalid_argument("DFTB3: diagonal third order requires ThreeOb");
    if (order != third_order_)
    {
        third_order_ = order;
        workspace_.reset();
    }
}

DFTB3::DFTB3(DftbSkSet sk_set, DftbBoundary boundary, double electronic_temperature) : DFTB3(sk_set, boundary)
{
    if (sk_set != DftbSkSet::ThreeOb || boundary != DftbBoundary::cluster)
        throw std::invalid_argument("DFTB3: Fermi filling requires a ThreeOb cluster");
    if (!std::isfinite(electronic_temperature) || electronic_temperature < 0.)
        throw std::invalid_argument("DFTB3: electronic_temperature must be finite and nonnegative [K]");
    electronic_temperature_ = electronic_temperature;
    hubbard_du_ha_ = basis_data::k3obHubbardDerivsHa;
}

void DFTB3::clear_results_()
{
    Semiempirical::clear_results_();
    last_spin_.clear();
    mutable_scc_iterations_() = 0;
    e2_ = e3_ = scc_residual_ = std::numeric_limits<double>::quiet_NaN();
}

void DFTB3::set_spin(std::vector<basis_data::DftbSpinConstant> w_ha, bool shell_resolved)
{
    if (multiplicity_ == 1 || w_ha.empty())
        throw std::invalid_argument("DFTB3: set_spin needs multiplicity > 1 and a nonempty table of spin constants");
    for (const auto& row : w_ha)
    {
        if (row.n_shell < 1 || row.n_shell > 2)
            throw std::invalid_argument("DFTB3: spin constants require one or two shells");
        for (int i = 0; i < row.n_shell; ++i)
        {
            for (int j = 0; j < row.n_shell; ++j)
            {
                if (!std::isfinite(row.w_ha[i][j]) || row.w_ha[i][j] != row.w_ha[j][i])
                    throw std::invalid_argument("DFTB3: spin constants must be finite and symmetric");
            }
        }
    }
    if (workspace_)
        throw std::logic_error("DFTB3: set spin constants before building the driver");
    spin_w_ha_ = std::move(w_ha);
    shell_resolved_spin_ = shell_resolved;
    clear_results_();
}

void DFTB3::set_k_points(Sampling sampling)
{
    if (const auto* list = std::get_if<ATV::electronic::KPointList>(&sampling);
        list && std::ranges::any_of(list->weights, [](double weight) { return weight < 0.; }))
    {
        throw std::invalid_argument("DFTB3: occupation weights must be nonnegative");
    }
    const bool beyond = beyond_gamma(cpu::electronic::sample_kpoints(sampling));
    if (beyond && (boundary_ != DftbBoundary::lattice || sk_set_ != DftbSkSet::ThreeOb))
        throw std::invalid_argument("DFTB3: k points beyond Gamma require a ThreeOb lattice");
    sampling_ = std::move(sampling);
    mesh_ = beyond;
    workspace_.reset();
}

namespace
{
double lattice_reach()
{
    static const double reach = [] {
        double radius = internal::Dftb3Lattice::ewald_cutoff;
        for (const auto& a : basis_data::kDftb3obElements)
        {
            for (const auto& b : basis_data::kDftb3obElements)
                radius = std::max(radius, internal::Dftb3Scc::screening_cutoff(a.hubbard_u, b.hubbard_u));
        }
        return std::max(radius * units::kBohrInAngstrom, internal::DftbImages::bond_cutoff());
    }();
    return reach;
}
} // namespace

AccReal DFTB3::neighbor_cutoff() const
{
    const double cutoff = dispersion_ ? dispersion_->cutoff : 0.;
    if (boundary_ != DftbBoundary::lattice || sk_set_ != DftbSkSet::ThreeOb)
        return cutoff;
    // Full Gamma SCC needs explicit image rows only for standalone stress.
    if (dispersion_ && !needs_scc_images_())
        return cutoff;
    return std::max(cutoff, lattice_reach());
}

std::span<const GhostField> DFTB3::declare_ghosts() const
{
    if (!as_neighbor_consumer())
        return {};
    static constexpr GhostField fields[]{
        GhostField::read_stable(kAtom_tag, "DFTB3"), GhostField::read_each_step(kAtom_x, "DFTB3"),
        GhostField::read_each_step(kAtom_y, "DFTB3"), GhostField::read_each_step(kAtom_z, "DFTB3")};
    return fields;
}

namespace internal
{
// A driver may reorder atoms between force calls. Rebind AO ranges to
// the current rows while retaining storage for the same basis size.
int Dftb3Density::bind_atoms(Frame& f, int charge)
{
    if (f.nlocal() != n)
        throw std::invalid_argument("DFTB3: rebuild after changing atom count");
    const auto z = f.span(kAtom_atomic_number);
    std::int64_t electrons = -static_cast<std::int64_t>(charge);
    for (int a = 0; a < n; ++a)
    {
        el[a] = &element_3ob(z[a]);
        offset[a + 1] = offset[a] + el[a]->n_ao;
        electrons += static_cast<int>(el[a]->n_val);
        u[a] = el[a]->hubbard_u;
        species[a] = z[a];
    }
    if (electrons <= 0 || electrons > 2 * static_cast<std::int64_t>(offset.back()))
        throw std::invalid_argument("DFTB3: charge must leave a positive electron count within the basis capacity");
    if (unpaired)
    {
        const auto counts = dftb2::resolve_occupancy(static_cast<double>(electrons), unpaired + 1);
        if (counts.n_alpha > offset.back())
            throw std::invalid_argument("DFTB3: multiplicity exceeds orbital capacity");
        return counts.n_alpha;
    }
    if (electrons % 2)
        throw std::invalid_argument("DFTB3: closed shell requires even electron count");

    return static_cast<int>(electrons / 2);
}

Dftb3Density::Dftb3Density(Frame& f, const DFTB3& method, bool need_forces)
    : unpaired(method.multiplicity() - 1), n(f.nlocal()), species(n), offset(n + 1), el(n), u(n), du(n), x(n), y(n),
      bz(n), dist(method.boundary() == DftbBoundary::cluster ? static_cast<size_t>(n) * n : 0), v(n), kernel(n),
      occ(bind_atoms(f, method.charge())), requested_columns(occ)
{
    if (method.boundary() == DftbBoundary::lattice)
        lattice = std::make_unique<Dftb3Lattice>(n);
    m = offset.back();

    // Convert just the 3ob inputs and outputs. A converted Frame
    // would allocate and copy unrelated columns on every driver step.
    if (units::needs_conversion(f, "electronic"))
    {
        const auto native = units::PhysicalUnits::from_style("electronic");
        const auto run = units::PhysicalUnits::from_style(units::frame_profile(f), units::reduced_reference(f));
        to_angstrom = units::convert(1., run.length(), native.length());
        from_ev = units::convert(1., native.energy(), run.energy());
        from_force = units::convert(1., native.force(), run.force());
        from_charge = units::convert(1., native.charge(), run.charge());
    }
    if (method.dispersion())
        dispersion.emplace(f, *method.dispersion(), to_angstrom);
    if (!lattice && !unpaired)
    {
        const double width = method.electronic_temperature() * units::kB_ev_per_k * units::kEvInHartree;
        filling.emplace(m, occ, Gfn1Filling::HartreeWidth{width});
        // The Coulomb tail needs every molecular partner, even beyond the SK cutoff.
        // Keep only the complete row topology. It survives reordering and motion
        // because every launch recomputes displacements in open space.
        Frame positions(n);
        double diameter2 = 0.;
        for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            const auto source = f.span(key);
            auto column = positions.span(key);
            double lo = 0.;
            double hi = 0.;
            for (int a = 0; a < n; ++a)
            {
                const double value = (source[a] - source[0]) * to_angstrom;
                if (!std::isfinite(value))
                    throw std::invalid_argument("DFTB3: nonfinite position");
                column[a] = static_cast<StorageReal>(value);
                lo = std::min(lo, value);
                hi = std::max(hi, value);
            }
            diameter2 += (hi - lo) * (hi - lo);
        }
        const double reach = std::sqrt(diameter2) * 1.001 + .01;
        if (!std::isfinite(reach))
            throw std::invalid_argument("DFTB3: nonfinite cluster diameter");
        NeighborList<> neighbor(reach, 0.);
        FramePairs snapshot(positions, neighbor);
        kernel.bind_cluster(NearestPairs(snapshot.context(), NeighborListMode::Full, reach, "DFTB3").list());
    }
    if (lattice && method.as_neighbor_consumer())
    {
        const Box box(f.box.cell() * (to_angstrom * units::kAngstromInBohr), f.box.periodic());
        if (!(box.volume() > 0.) || !std::isfinite(box.volume()) ||
            box.periodic() != std::array<bool, 3>{true, true, true})
            throw std::invalid_argument("DFTB3: lattice requires a fully periodic 3D cell");
        const double reach = DftbImages::bond_cutoff() * units::kAngstromInBohr;
        lattice->prepare_cell(box, reach);
        // Diagonal SCC also needs image rows at Gamma, where stress uses real orbitals.
        const auto points = cpu::electronic::sample_kpoints(method.k_points());
        if (beyond_gamma(points))
            mesh.emplace(m, occ, points, box, reach);
    }
    if (!mesh)
    {
        eigen = std::make_unique<FactoredOrbitals>(m);
        eps.resize({static_cast<std::size_t>(m)});
    }
    if (need_forces)
    {
        force = std::make_unique<ForceScratch3ob>(mesh ? 0 : m, mesh || filling ? 0 : occ);
        for (auto& axis : forces)
            axis.resize(n);
    }
    diag.resize(m);
    ao_shift.resize(m);
    const auto count = static_cast<std::size_t>(m);
    for (auto* matrix : {&h0, &s})
        matrix->resize({count, count});
    if (unpaired)
    {
        if (method.spin_w_ha().empty())
            throw std::invalid_argument("DFTB3: supply spin constants with set_spin before evaluating an open shell");
        auto& channel = spin.emplace();
        bind_spin(channel.layout, method);
        channel.charge.resize(n);
        channel.diag.resize(m);
        channel.magnetic.resize(m);
        channel.eps.resize({count});
        channel.h.resize({count, count});
        channel.p.resize({count, count});
    }
    if (!mesh)
    {
        for (auto* matrix : {&h, &p})
            matrix->resize({count, count});
    }
}

// Atomic spin is a one-site block per atom. Both resolutions then use
// the same contraction, Mulliken differences and overlap derivative.
void Dftb3Density::bind_spin(ShellSpin& layout, const DFTB3& method) const
{
    layout.offset.assign(1, 0);
    layout.ao_shell.clear();
    layout.w_ev.clear();
    if (method.shell_resolved_spin())
    {
        for (int a = 0; a < n; ++a)
            layout.append(species[a], el[a]->n_ao, method.spin_w_ha());
        return;
    }
    collapse_spin_w_ev(method.spin_w_ha(), species, layout.w_ev);
    layout.shift.resize(n);
    for (int a = 0; a < n; ++a)
    {
        layout.offset.push_back(a + 1);
        layout.ao_shell.insert(layout.ao_shell.end(), el[a]->n_ao, a);
    }
}

void Dftb3Density::initialize(std::vector<double>& q, int charge) const
{
    std::fill_n(q.begin(), n, -static_cast<double>(charge) / n);
    if (spin)
    {
        std::fill(q.begin() + n, q.end(), 0.);
        for (int a = 0; a < n; ++a)
            q[n + spin->layout.offset[a + 1] - 1] = static_cast<double>(unpaired) / n;
    }
}

double Dftb3Density::prepare_geometry(Frame& f, const DFTB3& method, const std::array<double, 96>& derivatives,
                                      const DftbImages* images, const PairList* molecule)
{
    const auto z = f.span(kAtom_atomic_number);
    correction = nullptr;
    if (bind_atoms(f, method.charge()) != occ || offset.back() != m)
        throw std::invalid_argument("DFTB3: rebuild after changing basis size or occupancy");
    if (spin)
    {
        if (!molecule || molecule->inum != n)
            throw std::runtime_error("DFTB3: register a full NeighborList covering the entire molecule");
        bind_spin(spin->layout, method);
    }
    h0.fill(0.);
    s.fill(0.);
    const auto source_x = f.span(kAtom_x);
    const auto source_y = f.span(kAtom_y);
    const auto source_z = f.span(kAtom_z);
    for (int a = 0; a < n; ++a)
    {
        du[a] = derivatives[z[a]];
        x[a] = source_x[a] * to_angstrom * units::kAngstromInBohr;
        y[a] = source_y[a] * to_angstrom * units::kAngstromInBohr;
        bz[a] = source_z[a] * to_angstrom * units::kAngstromInBohr;
    }
    double rep = 0;
    for (int a = 0; a < n; ++a)
    {
        for (int i = offset[a]; i < offset[a + 1]; ++i)
        {
            h0(i, i) = i == offset[a] ? el[a]->e_s : el[a]->e_p;
            s(i, i) = 1;
        }
    }
    const bool diagonal = method.third_order() == DftbThirdOrder::diagonal;
    if (lattice)
    {
        const Box box(f.box.cell() * (to_angstrom * units::kAngstromInBohr), f.box.periodic());
        rep = lattice->refresh(box, species, offset, u, du, x, y, bz, h0, s, kernel, method.hydrogen_damping(), images,
                               mesh ? &*mesh : nullptr, diagonal);
    }
    else
    {
        for (int a = 0; a < n; ++a)
        {
            auto direct = [&](int b) {
                const double dx = x[b] - x[a];
                const double dy = y[b] - y[a];
                const double dz = bz[b] - bz[a];
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                dist[a * species.size() + b] = dist[b * species.size() + a] = r;
                if (!std::isfinite(r))
                    throw std::invalid_argument("DFTB3: nonfinite distance");
                if (r > sk_cutoff_3ob(z[a], z[b]))
                    return;
                fill_sk_block_3ob(*el[a], *el[b], z[a], z[b], dx, dy, dz, r, h0, s, offset[a], offset[b]);
                rep += rep_3ob(pair_3ob(z[a], z[b]), r);
            };
            if (molecule)
            {
                molecular_bonds_3ob(*molecule, a, direct);
            }
            else
            {
                for (int b : kernel.cluster_neighbors(a))
                {
                    if (b > a)
                        direct(b);
                }
            }
        }
        kernel.refresh(u, du, dist, species, method.hydrogen_damping(), diagonal);
    }
    if (!mesh)
        eigen->factor(s);
    return rep;
}

// Split the joint SCC iterate at the atom count. The charge kernel only
// sees electron excess, while W acts on the remaining magnetic populations.
void Dftb3Density::update_spin(Spin& channel, const std::vector<double>& populations)
{
    auto& layout = channel.layout;
    auto& charge = channel.charge;
    auto& magnetic = channel.magnetic;
    std::copy_n(populations.begin(), charge.size(), charge.begin());
    layout.contract(std::span(populations).subspan(charge.size()));
    for (std::size_t i = 0; i < magnetic.size(); ++i)
        magnetic[i] = layout.shift[layout.ao_shell[i]] * units::kEvInHartree;
}

void Dftb3Density::apply_dispersion(const LaunchContext& ctx, bool gradients)
{
    if (!dispersion)
        throw std::logic_error("DFTB3: set dispersion before building the evaluator");
    correction = &dispersion->evaluate(ctx, species, gradients);
}

void Dftb3Density::shift(const std::vector<double>& q)
{
    if (spin)
        update_spin(*spin, q);
    kernel.molecular_potential(spin ? spin->charge : q, v);
    for (int a = 0; a < n; ++a)
        std::fill(ao_shift.begin() + offset[a], ao_shift.begin() + offset[a + 1], mesh ? 0.5 * v[a] : v[a]);
    if (mesh)
        return;
    if (spin)
    {
        for (int i = 0; i < m; ++i)
        {
            spin->diag[i] = ao_shift[i] - spin->magnetic[i];
            ao_shift[i] += spin->magnetic[i];
        }
        dftb2::apply_shift(h0, s, spin->diag, spin->h);
    }
    dftb2::apply_shift(h0, s, ao_shift, h);
}

void Dftb3Density::diagonalize()
{
    if (mesh)
    {
        mesh->solve(ao_shift);
        return;
    }
    // Each shift rebuilds h. Reuse it for occupied and requested virtual orbitals.
    int columns = requested_columns;
    eigen->diagonalize(h, eps, [this, &columns](const auto& levels) {
        if (filling)
        {
            // Match the zero-temperature energy resolution of the 3ob mesh.
            filling->fill(levels, 1., 1e-12);
            columns = std::max(columns, filling->active_columns());
        }
        return columns;
    });
    eigen->backtransform(h, columns);
    if (filling)
    {
        filling->density(h, p, false);
    }
    else
    {
        build_density(h, m, occ, spin ? 1. : 2., p);
    }
    if (spin)
    {
        const int beta = occ - unpaired;
        eigen->diagonalize(spin->h, spin->eps, [beta](const auto&) { return beta; });
        eigen->backtransform(spin->h, beta);
        build_density(spin->h, m, beta, 1., spin->p);
    }
}

double Dftb3Density::populations(const std::vector<double>& q, std::vector<double>& next)
{
    if (mesh)
    {
        mesh->populations(diag);
    }
    else
    {
        ps_diagonal(p, s, m, diag);
    }
    if (spin)
    {
        ps_diagonal(spin->p, s, m, spin->diag);
        std::fill(next.begin() + n, next.end(), 0.);
    }
    for (int a = 0; a < n; ++a)
    {
        next[a] = -el[a]->n_val;
        for (int i = offset[a]; i < offset[a + 1]; ++i)
        {
            const double beta = spin ? spin->diag[i] : 0.;
            next[a] += diag[i] + beta;
            if (spin)
                next[n + spin->layout.ao_shell[i]] += diag[i] - beta;
        }
    }
    double residual = 0;
    for (std::size_t i = 0; i < q.size(); ++i)
        residual = std::max(residual, std::abs(next[i] - q[i]));
    return residual;
}

// E_spin = m^T W m / 2 in eV. Retain Wm in Hartree for the Pulay term.
double Dftb3Density::spin_energy(const std::vector<double>& q, std::vector<double>& moments) const
{
    moments.assign(n, 0.);
    if (!spin)
        return 0.;
    const auto& layout = spin->layout;
    const auto first = q.begin() + n;
    for (int a = 0; a < n; ++a)
        moments[a] = std::accumulate(first + layout.offset[a], first + layout.offset[a + 1], 0.);
    return 0.5 * std::inner_product(first, q.end(), layout.shift.begin(), 0.);
}

Dftb3Density::Energy Dftb3Density::energy_ev(const std::vector<double>& q, double repulsion_ha) const
{
    const double second = kernel.second_order_energy(q) * units::kHartreeInEv;
    const double third = kernel.third_order_energy(q) * units::kHartreeInEv;
    double band = mesh ? mesh->band_energy() : trace_product(p, h0);
    if (spin)
        band += trace_product(spin->p, h0);
    const double d3 = correction ? correction->energy * units::kHartreeInEv : 0.;
    const double internal = (band + repulsion_ha) * units::kHartreeInEv + second + third + d3;
    const double ts = filling ? filling->ts_eh() * units::kHartreeInEv : 0.;
    return {internal - ts, second, third, internal, filling ? filling->entropy() : 0.};
}

void Dftb3Density::prepare_force_density()
{
    if (mesh)
    {
        mesh->weight_density();
    }
    else if (filling)
    {
        // At fixed electron count the occupation response cancels against T dS.
        filling->density(h, force->W, true);
    }
    else if (spin)
    {
        spin_force_densities_3ob(*force, h, spin->h, eps, spin->eps, occ, occ - unpaired, spin->magnetic, p, spin->p,
                                 h0);
    }
    else
    {
        weighted_density(h, eps, m, occ, 2., force->W, force->scaled);
    }
}

void Dftb3Density::publish(Frame& f, const std::vector<double>& q, bool want_forces, bool accumulate,
                           const DftbImages* images, std::array<double, 6>* stress, const PairList* molecule)
{
    if (stress && (!images || !lattice))
        throw std::logic_error("DFTB3: stress requires a full periodic NeighborList");
    if (want_forces || stress != nullptr)
    {
        if (!force)
            throw std::logic_error("DFTB3: prepare derivative storage before requesting forces or stress");
        for (auto& axis : forces)
            std::ranges::fill(axis, 0.);
        prepare_force_density();
        const double volume = f.box.volume() * to_angstrom * to_angstrom * to_angstrom;
        if (!lattice && !spin)
            molecule = &kernel.cluster_pairs();
        analytic_forces_3ob(*force, n, el, offset, species, x, y, bz, q, forces[0].data(), forces[1].data(),
                            forces[2].data(), want_forces, stress ? stress->data() : nullptr, volume, &kernel, v, p,
                            lattice.get(), mesh ? &*mesh : nullptr, images, molecule);
        if (stress)
        {
            std::array<double, 6> strain{};
            lattice->add_strain(q, species, u, du, *images, strain.data());
            auto& virial = f.meta.get(kStress);
            const double pressure = pressure_per_ev_a3(f);
            for (std::size_t i = 0; i < stress->size(); ++i)
            {
                // D3 returns the negative strain derivative in Hartree. Both
                // terms count the two entries varied by a symmetric shear.
                double& value = (*stress)[i];
                const double d3 = correction ? correction->virial[i] : 0.;
                value += (d3 - strain[i]) * units::kHartreeInEv / volume;
                if (i >= 3)
                    value *= 0.5;
                virial[i] = (accumulate ? virial[i] : 0.) + frame_energy(value * volume);
                value *= pressure;
            }
        }
    }
    if (want_forces)
    {
        int axis = 0;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            auto col = f.span(key);
            for (int a = 0; a < n; ++a)
            {
                const double d3 =
                    correction ? correction->forces[a][axis] * units::kHartreeInEv * units::kAngstromInBohr : 0.;
                col[a] = (accumulate ? col[a] : 0.) + (forces[axis][a] + d3) * from_force;
            }
            ++axis;
        }
    }
    auto charge = f.span(kAtom_charge);
    for (int a = 0; a < n; ++a)
        charge[a] = -q[a] * from_charge;
}
} // namespace internal

struct DFTB3::Molecular
{
    internal::Dftb3Density density;
    std::vector<double> q, next;
    internal::ChargeMixer mixer;
    double residual = 0, tolerance = 0;
    internal::SccResidual criterion{residual, tolerance};
    std::array<internal::SccStep, 5> stages{
        {{scc::Phase::shift, "scc_shift", [this] { density.shift(q); }},
         {scc::Phase::diagonalize, "scc_diagonalize", [this] { density.diagonalize(); }},
         {scc::Phase::charges, "scc_charges", [this] { residual = density.populations(q, next); }},
         {scc::Phase::mix, "scc_mix", [this] { q = criterion.accepts() ? next : mixer.next(q, next); }},
         {scc::Phase::check, "scc_check", {}}}};
    std::optional<Runtime> standalone;
    Runtime* host;
    SccDriver driver;

    Molecular(Frame& f, Runtime* parent, const DFTB3& method, bool need_forces)
        : density(f, method, need_forces), q(density.population_count()), next(q.size()), mixer(method.mix_beta(), 6),
          host(parent)
    {
        mixer.reset(q.size(), method.mix_beta());
        for (int i = 0; i < 5; ++i)
            driver.on(static_cast<scc::Phase>(i)).add_ref(stages[i]);
        driver.add_criterion_ref(criterion);
        if (!host)
        {
            host = &standalone.emplace();
            host->init();
            host->set_frame(f);
        }
        driver.build_on(*host);
        // ScopedPlan registers the nested profile sites on first activation.
        Runtime::ScopedPlan register_sites(*host, *driver.execution_plan());
    }

    ~Molecular()
    {
        if (standalone)
            driver.destroy_on(*standalone);
    }
    // The stages hold the address of this object.
    Molecular(const Molecular&) = delete;
    Molecular& operator=(const Molecular&) = delete;

    std::pair<double, int> solve(Frame& f, const DFTB3& method, const std::array<double, 96>& derivatives,
                                 const internal::DftbImages* images, const PairList* molecule = nullptr)
    {
        const double rep = density.prepare_geometry(f, method, derivatives, images, molecule);
        density.initialize(q, method.charge());
        mixer.reset(q.size(), method.mix_beta());
        tolerance = method.tol();
        const auto iterations = driver.run_nested(host->context(), host->frame(), method.max_iter());
        return {rep, static_cast<int>(iterations)};
    }

    void require_convergence() const
    {
        if (!driver.converged())
            throw std::runtime_error("DFTB3: SCC did not converge; raise max_iter or lower the mixing fraction");
    }
};

void DFTB3::build(const BuildContext& ctx) { prepare_(ctx.frame, ctx.runtime.exec.runtime); }

void DFTB3::prepare_neighbor_cell(const Frame& frame) const
{
    if (workspace_ && workspace_->density.dispersion)
        workspace_->density.dispersion->reserve_images(frame);
}

void DFTB3::prepare_(Frame& frame, Runtime* host)
{
    if (sk_set_ != DftbSkSet::ThreeOb)
        return;
    const auto* derivatives = boundary_ == DftbBoundary::lattice ? &require_derivatives_(frame) : nullptr;
    mutable_charges_().reserve(frame.nlocal());
    last_spin_.reserve(frame.nlocal());
    workspace_ = std::make_shared<Molecular>(frame, host, *this, true);
    occupations_.reserve(workspace_->density.m);
    if (derivatives && !needs_scc_images_())
        workspace_->density.prepare_geometry(frame, *this, *derivatives);
}

void DFTB3::destroy(const DestroyContext& ctx)
{
    if (workspace_ && ctx.runtime.exec.runtime)
        workspace_->driver.destroy_on(*ctx.runtime.exec.runtime);
    workspace_.reset();
}

double DFTB3::molecular(Frame& f, const std::array<double, 96>& derivatives, bool want_forces,
                        const LaunchContext* launch_ctx, std::array<double, 6>* stress)
{
    std::optional<Molecular> local;
    if (!launch_ctx)
    {
        local.emplace(f, nullptr, *this, want_forces || stress != nullptr);
    }
    else if (!workspace_)
    {
        throw std::logic_error("DFTB3: build before molecular launch");
    }
    auto& w = local ? *local : *workspace_;
    std::optional<FramePairs> snapshot;
    std::optional<internal::DftbImages> rows;
    std::optional<LaunchContext> standalone;
    const double scale = w.density.angstrom_per_length();
    const double cutoff = stress ? std::max(neighbor_cutoff(), lattice_reach()) : neighbor_cutoff();
    const double reach = cutoff / scale;
    const internal::MolecularRows molecular_rows(multiplicity_ > 1, f, launch_ctx, reach);
    const auto* neighbors = molecular_rows.context();
    if (!neighbors && (as_neighbor_consumer() || stress))
    {
        // A cluster ignores the Frame box, even for a wrapped input.
        std::optional<Frame> open;
        if (boundary_ == DftbBoundary::cluster)
        {
            open.emplace(f.nlocal());
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                std::copy_n(f.span(key).data(), f.nlocal(), open->span(key).data());
        }
        const double search = internal::DftbImages::snapshot_reach(reach);
        auto& pairs = snapshot.emplace(open ? *open : f, search, NeighborListMode::Full);
        neighbors = &standalone.emplace(pairs.context());
        if (w.density.dispersion)
            w.density.dispersion->reserve_images(neighbors->frame);
    }
    if (needs_scc_images_() || stress)
        rows.emplace(*neighbors, reach, scale * units::kAngstromInBohr);
    const auto* images = rows ? &*rows : nullptr;
    const auto* molecule = multiplicity_ > 1 ? molecular_rows.list() : nullptr;
    const auto [rep, iterations] = w.solve(f, *this, derivatives, images, molecule);
    mutable_scc_iterations_() = iterations;
    scc_residual_ = w.residual;
    w.require_convergence();
    if (dispersion_)
        w.density.apply_dispersion(*neighbors, want_forces || stress != nullptr);
    if (w.density.spin)
        internal::Dftb3Density::update_spin(*w.density.spin, w.q);
    const double magnetic_ev = w.density.spin_energy(w.q, last_spin_);
    const auto& charge = w.density.spin ? w.density.spin->charge : w.q;
    const auto energy = w.density.energy_ev(charge, rep);
    const auto occupations = w.density.occupations();
    occupations_.assign(occupations.begin(), occupations.end());
    internal_energy_ = energy.internal + magnetic_ev;
    entropy_ = energy.entropy;
    e2_ = energy.second;
    e3_ = energy.third;
    set_energy_ev_(energy.total + magnetic_ev);
    mutable_charges_().resize(charge.size());
    std::ranges::transform(charge, mutable_charges_().begin(), std::negate{});
    w.density.publish(f, charge, want_forces, launch_ctx != nullptr, images, stress, molecule);
    return w.density.frame_energy(energy_ev_());
}

TdDftbResult DFTB3::td_casida(const Frame& frame, int n_states, int n_occ_window, int n_virt_window) const
{
    if (multiplicity_ != 1)
        throw std::invalid_argument("DFTB3::td_casida requires a closed shell");
    if (sk_set_ != DftbSkSet::ThreeOb || boundary_ != DftbBoundary::cluster)
        throw std::invalid_argument("DFTB3::td_casida requires a ThreeOb cluster");
    if (charge_ != 0)
        throw std::invalid_argument("DFTB3::td_casida requires a neutral cluster");
    if (electronic_temperature_ > 0.)
        throw std::invalid_argument("DFTB3::td_casida requires zero electronic temperature");
    const auto& derivatives = require_derivatives_(frame);
    Frame whole = units::needs_conversion(frame, "electronic") ? units::convert(frame, "electronic") : Frame(frame);
    const cpu::internal::OpenPositions open(whole);
    Molecular w(whole, nullptr, *this, false);
    auto& density = w.density;
    TdDftbResult out;
    out.n_atoms = density.n;
    internal::select_casida_pairs(out, n_states, density.occ, density.m, n_occ_window, n_virt_window);
    density.requested_columns = out.pair_virt.back() + 1;
    w.solve(whole, *this, derivatives, nullptr);
    w.require_convergence();
    if (density.filling && density.filling->active_columns() > density.occ)
        throw std::runtime_error("DFTB3::td_casida: non-positive orbital gap within the frontier tolerance");
    auto kernel = density.kernel.molecular_hessian(w.q);
    for (double& value : kernel)
        value *= units::kHartreeInEv;
    const linalg::RealVector eps_ev = density.eps * units::kHartreeInEv;
    internal::solve_real_casida(out, n_states, whole, density.offset, density.s, density.h, eps_ev, kernel);
    return out;
}
} // namespace ATV::cpu::semiempirical
