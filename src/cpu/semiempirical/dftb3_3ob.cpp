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
#include <memory>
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
    if (electrons % 2)
        throw std::invalid_argument("DFTB3: closed shell requires even electron count");

    return static_cast<int>(electrons / 2);
}

Dftb3Density::Dftb3Density(Frame& f, const DFTB3& method, bool need_forces)
    : n(f.nlocal()), species(n), offset(n + 1), el(n), u(n), du(n), x(n), y(n), bz(n),
      dist(method.boundary() == DftbBoundary::cluster ? static_cast<size_t>(n) * n : 0), v(n), kernel(n),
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
    if (!lattice)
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
    else if (method.as_neighbor_consumer())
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
    if (!mesh)
    {
        for (auto* matrix : {&h, &p})
            matrix->resize({count, count});
    }
}

double Dftb3Density::prepare_geometry(Frame& f, const DFTB3& method, const std::array<double, 96>& derivatives,
                                      const DftbImages* images)
{
    const auto z = f.span(kAtom_atomic_number);
    correction = nullptr;
    if (bind_atoms(f, method.charge()) != occ || offset.back() != m)
        throw std::invalid_argument("DFTB3: rebuild after changing basis size or occupancy");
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
            for (int b : kernel.cluster_neighbors(a))
            {
                if (b <= a)
                    continue;
                const double dx = x[b] - x[a];
                const double dy = y[b] - y[a];
                const double dz = bz[b] - bz[a];
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                dist[a * species.size() + b] = dist[b * species.size() + a] = r;
                if (!std::isfinite(r))
                    throw std::invalid_argument("DFTB3: nonfinite distance");
                if (r > sk_cutoff_3ob(z[a], z[b]))
                    continue;
                fill_sk_block_3ob(*el[a], *el[b], z[a], z[b], dx, dy, dz, r, h0, s, offset[a], offset[b]);
                rep += rep_3ob(pair_3ob(z[a], z[b]), r);
            }
        }
        kernel.refresh(u, du, dist, species, method.hydrogen_damping(), diagonal);
    }
    if (!mesh)
        eigen->factor(s);
    return rep;
}

void Dftb3Density::apply_dispersion(const LaunchContext& ctx, bool gradients)
{
    if (!dispersion)
        throw std::logic_error("DFTB3: set dispersion before building the evaluator");
    correction = &dispersion->evaluate(ctx, species, gradients);
}

void Dftb3Density::shift(const std::vector<double>& q)
{
    kernel.molecular_potential(q, v);
    for (int a = 0; a < n; ++a)
        std::fill(ao_shift.begin() + offset[a], ao_shift.begin() + offset[a + 1], 0.5 * v[a]);
    if (mesh)
        return;
    for (int j = 0; j < m; ++j)
    {
        for (int i = 0; i < m; ++i)
            h(i, j) = h0(i, j) + s(i, j) * (ao_shift[i] + ao_shift[j]);
    }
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
        build_density(h, m, occ, 2, p);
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
    double residual = 0;
    for (int a = 0; a < n; ++a)
    {
        next[a] = -el[a]->n_val;
        for (int i = offset[a]; i < offset[a + 1]; ++i)
            next[a] += diag[i];
        residual = std::max(residual, std::abs(next[a] - q[a]));
    }
    return residual;
}

Dftb3Density::Energy Dftb3Density::energy_ev(const std::vector<double>& q, double repulsion_ha) const
{
    const double second = kernel.second_order_energy(q) * units::kHartreeInEv;
    const double third = kernel.third_order_energy(q) * units::kHartreeInEv;
    const double band = mesh ? mesh->band_energy() : trace_product(p, h0);
    const double d3 = correction ? correction->energy * units::kHartreeInEv : 0.;
    const double internal = (band + repulsion_ha) * units::kHartreeInEv + second + third + d3;
    const double ts = filling ? filling->ts_eh() * units::kHartreeInEv : 0.;
    return {internal - ts, second, third, internal, filling ? filling->entropy() : 0.};
}

void Dftb3Density::publish(Frame& f, const std::vector<double>& q, bool want_forces, bool accumulate,
                           const DftbImages* images, std::array<double, 6>* stress)
{
    if (stress && (!images || !lattice || mesh))
        throw std::logic_error("DFTB3: Gamma stress requires a full periodic NeighborList");
    if (want_forces || stress != nullptr)
    {
        if (!force)
            throw std::logic_error("DFTB3: prepare derivative storage before requesting forces or stress");
        for (auto& axis : forces)
            std::ranges::fill(axis, 0.);
        if (mesh)
        {
            mesh->weight_density();
        }
        else if (filling)
        {
            // At fixed electron count the occupation response cancels against T dS.
            filling->density(h, force->W, true);
        }
        else
        {
            weighted_density(h, eps, m, occ, 2., force->W, force->scaled);
        }
        const double volume = f.box.volume() * to_angstrom * to_angstrom * to_angstrom;
        const auto* molecule = lattice ? nullptr : &kernel.cluster_pairs();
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
        : density(f, method, need_forces), q(f.nlocal()), next(f.nlocal()), mixer(method.mix_beta(), 6), host(parent)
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
                                 const internal::DftbImages* images)
    {
        const double rep = density.prepare_geometry(f, method, derivatives, images);
        std::ranges::fill(q, -static_cast<double>(method.charge()) / static_cast<double>(q.size()));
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
    workspace_ = std::make_shared<Molecular>(frame, host, *this, true);
    occupations_.reserve(workspace_->density.m);
    mutable_charges_().reserve(frame.nlocal());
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
    const auto* neighbors = launch_ctx;
    if (as_neighbor_consumer() || stress != nullptr)
    {
        const double cutoff = stress ? std::max(neighbor_cutoff(), lattice_reach()) : neighbor_cutoff();
        const double reach = cutoff / w.density.angstrom_per_length();
        if (!neighbors)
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
            neighbors =
                &standalone.emplace(snapshot.emplace(open ? *open : f, search, NeighborListMode::Full).context());
            if (w.density.dispersion)
                w.density.dispersion->reserve_images(neighbors->frame);
        }
        if (needs_scc_images_() || stress)
            rows.emplace(*neighbors, reach, w.density.angstrom_per_length() * units::kAngstromInBohr);
    }
    const auto* images = rows ? &*rows : nullptr;
    const auto [rep, iterations] = w.solve(f, *this, derivatives, images);
    mutable_scc_iterations_() = iterations;
    scc_residual_ = w.residual;
    w.require_convergence();
    if (dispersion_)
        w.density.apply_dispersion(*neighbors, want_forces || stress != nullptr);
    const auto energy = w.density.energy_ev(w.q, rep);
    const auto occupations = w.density.occupations();
    occupations_.assign(occupations.begin(), occupations.end());
    internal_energy_ = energy.internal;
    entropy_ = energy.entropy;
    e2_ = energy.second;
    e3_ = energy.third;
    set_energy_ev_(energy.total);
    mutable_charges_().resize(w.q.size());
    std::ranges::transform(w.q, mutable_charges_().begin(), std::negate{});
    w.density.publish(f, w.q, want_forces, launch_ctx != nullptr, images, stress);
    return w.density.frame_energy(energy_ev_());
}

TdDftbResult DFTB3::td_casida(const Frame& frame, int n_states, int n_occ_window, int n_virt_window) const
{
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
