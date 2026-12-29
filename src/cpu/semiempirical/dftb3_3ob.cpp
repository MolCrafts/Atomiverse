#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_kmesh.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"
#include "atomiverse/cpu/semiempirical/internal/scc_stages.h"
#include "atomiverse/cpu/semiempirical/scc_method.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <functional>
#include <memory>
#include <optional>

namespace ATV::cpu::semiempirical
{

void DFTB3::set_k_points(Sampling sampling)
{
    if (const auto* list = std::get_if<ATV::electronic::KPointList>(&sampling);
        list && std::ranges::any_of(list->weights, [](double weight) { return weight < 0.; }))
    {
        throw std::invalid_argument("DFTB3: occupation weights must be nonnegative");
    }
    const auto points = cpu::electronic::sample_kpoints(sampling);
    const bool beyond =
        points.size() != 1 || std::ranges::any_of(points.front().frac, [](double x) { return x != 0.; });
    if (beyond && (boundary_ != DftbBoundary::lattice || sk_set_ != DftbSkSet::ThreeOb))
        throw std::invalid_argument("DFTB3: k points beyond Gamma require a ThreeOb lattice");
    sampling_ = std::move(sampling);
    mesh_ = beyond;
    workspace_.reset();
}

AccReal DFTB3::neighbor_cutoff() const
{
    if (!mesh_)
        return 0.;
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

std::span<const GhostField> DFTB3::declare_ghosts() const
{
    if (!mesh_)
        return {};
    static constexpr GhostField fields[]{
        GhostField::read_stable(kAtom_tag, "DFTB3"), GhostField::read_each_step(kAtom_x, "DFTB3"),
        GhostField::read_each_step(kAtom_y, "DFTB3"), GhostField::read_each_step(kAtom_z, "DFTB3")};
    return fields;
}

struct DFTB3::Molecular
{
    int n, m;
    std::vector<int> species, offset;
    std::vector<const basis_data::Dftb3obElement*> el;
    std::vector<double> u, du, x, y, bz, dist, q, next, diag, v, ao_shift;
    linalg::RealMatrix h0, s, h, p;
    internal::Dftb3Scc kernel;
    std::unique_ptr<internal::Dftb3Lattice> lattice;
    std::optional<internal::Dftb3KMesh> mesh;
    internal::ChargeMixer mixer;
    int occ;
    std::unique_ptr<linalg::GeneralizedEigenSolver> eigen;
    std::unique_ptr<internal::ForceScratch3ob> force;
    std::array<std::vector<AccReal>, 3> forces;
    double to_angstrom = 1, from_ev = 1, from_force = 1, from_charge = 1;
    double residual = 0, tolerance = 0;
    internal::SccResidual criterion{residual, tolerance};
    std::array<internal::SccStep, 5> stages{
        {{scc::Phase::shift, "scc_shift",
          [this] {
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
          }},
         {scc::Phase::diagonalize, "scc_diagonalize",
          [this] {
              if (mesh)
              {
                  mesh->solve(ao_shift);
                  return;
              }
              eigen->solve(h, s);
              internal::build_density(eigen->eigenvectors(), m, occ, 2, p);
          }},
         {scc::Phase::charges, "scc_charges",
          [this] {
              if (mesh)
              {
                  mesh->populations(diag);
              }
              else
              {
                  internal::ps_diagonal(p, s, m, diag);
              }
              residual = 0;
              for (int a = 0; a < n; ++a)
              {
                  next[a] = -el[a]->n_val;
                  for (int i = offset[a]; i < offset[a + 1]; ++i)
                      next[a] += diag[i];
                  residual = std::max(residual, std::abs(next[a] - q[a]));
              }
          }},
         {scc::Phase::mix, "scc_mix", [this] { q = criterion.accepts() ? next : mixer.next(q, next); }},
         {scc::Phase::check, "scc_check", {}}}};
    std::optional<Runtime> standalone;
    Runtime* host;
    SccDriver driver;

    // A driver may reorder atoms between force calls. Rebind AO ranges to
    // the current rows while retaining storage for the same basis size.
    int bind_atoms(Frame& f)
    {
        if (f.nlocal() != n)
            throw std::invalid_argument("DFTB3: rebuild after changing atom count");
        const auto z = f.span(kAtom_atomic_number);
        int electrons = 0;
        for (int a = 0; a < n; ++a)
        {
            el[a] = &internal::element_3ob(z[a]);
            offset[a + 1] = offset[a] + el[a]->n_ao;
            electrons += static_cast<int>(el[a]->n_val);
            u[a] = el[a]->hubbard_u;
            species[a] = z[a];
        }
        if (electrons % 2)
            throw std::invalid_argument("DFTB3: closed shell requires even electron count");

        return electrons / 2;
    }

    Molecular(Frame& f, Runtime* parent, const DFTB3& method)
        : n(f.nlocal()), species(n), offset(n + 1), el(n), u(n), du(n), x(n), y(n), bz(n),
          dist(method.boundary() == DftbBoundary::cluster ? static_cast<size_t>(n) * n : 0), q(n), next(n), v(n),
          kernel(n), mixer(method.mix_beta(), 6), occ(bind_atoms(f)), host(parent)
    {
        if (method.boundary() == DftbBoundary::lattice)
            lattice = std::make_unique<internal::Dftb3Lattice>(n);
        m = offset.back();

        for (auto& axis : forces)
            axis.resize(n);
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
        if (method.mesh_)
        {
            const Box box(f.box.cell() * (to_angstrom * units::kAngstromInBohr), f.box.periodic());
            if (!(box.volume() > 0.) || !std::isfinite(box.volume()) ||
                box.periodic() != std::array<bool, 3>{true, true, true})
                throw std::invalid_argument("DFTB3: lattice requires a fully periodic 3D cell");
            const double reach = internal::DftbImages::bond_cutoff() * units::kAngstromInBohr;
            lattice->prepare_cell(box, reach);
            mesh.emplace(m, occ, cpu::electronic::sample_kpoints(method.k_points()), box, reach);
        }
        else
        {
            eigen = std::make_unique<linalg::GeneralizedEigenSolver>(m);
        }
        force = std::make_unique<internal::ForceScratch3ob>(mesh ? 0 : m, mesh ? 0 : occ);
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
        mixer.reset(n, method.mix_beta());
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

    double prepare_geometry(Frame& f, const DFTB3& method, const internal::DftbImages* images = nullptr)
    {
        const auto z = f.span(kAtom_atomic_number);
        if (bind_atoms(f) != occ || offset.back() != m)
            throw std::invalid_argument("DFTB3: rebuild after changing basis size or occupancy");
        h0.fill(0.);
        s.fill(0.);
        std::ranges::fill(q, 0.);
        mixer.reset(n, method.mix_beta());
        tolerance = method.tol();
        const auto source_x = f.span(kAtom_x);
        const auto source_y = f.span(kAtom_y);
        const auto source_z = f.span(kAtom_z);
        for (int a = 0; a < n; ++a)
        {
            du[a] = method.hubbard_du_ha()[z[a]];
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
        if (lattice)
        {
            const Box box(f.box.cell() * (to_angstrom * units::kAngstromInBohr), f.box.periodic());
            return lattice->refresh(box, species, offset, u, du, x, y, bz, h0, s, kernel, method.hydrogen_damping(),
                                    images, mesh ? &*mesh : nullptr);
        }
        for (int a = 0; a < n; ++a)
        {
            for (int b = a + 1; b < n; ++b)
            {
                const double dx = x[b] - x[a];
                const double dy = y[b] - y[a];
                const double dz = bz[b] - bz[a];
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                dist[a * species.size() + b] = dist[b * species.size() + a] = r;
                if (!std::isfinite(r))
                    throw std::invalid_argument("DFTB3: nonfinite distance");
                if (r > internal::sk_cutoff_3ob(z[a], z[b]))
                    continue;
                internal::fill_sk_block_3ob(*el[a], *el[b], z[a], z[b], dx, dy, dz, r, h0, s, offset[a], offset[b]);
                rep += internal::rep_3ob(internal::pair_3ob(z[a], z[b]), r);
            }
        }
        kernel.refresh(u, du, dist, species, method.hydrogen_damping());
        return rep;
    }

    void publish(Frame& f, bool want_forces, bool accumulate, const internal::DftbImages* images)
    {
        if (want_forces)
        {
            for (auto& axis : forces)
                std::ranges::fill(axis, 0.);
            if (mesh)
            {
                mesh->weight_density();
            }
            else
            {
                internal::weighted_density(eigen->eigenvectors(), eigen->eigenvalues(), m, occ, 2., force->W,
                                           force->scaled);
            }
            internal::analytic_forces_3ob(*force, n, el, offset, species, x, y, bz, q, forces[0].data(),
                                          forces[1].data(), forces[2].data(), true, nullptr, 0, &kernel, v, p,
                                          lattice.get(), mesh ? &*mesh : nullptr, images);
            int axis = 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                auto col = f.span(key);
                for (int a = 0; a < n; ++a)
                    col[a] = (accumulate ? col[a] : 0.) + forces[axis][a] * from_force;
                ++axis;
            }
        }
        auto charge = f.span(kAtom_charge);
        for (int a = 0; a < n; ++a)
            charge[a] = -q[a] * from_charge;
    }
};

void DFTB3::build(const BuildContext& ctx) { prepare_(ctx.frame, ctx.runtime.exec.runtime); }

void DFTB3::prepare_(Frame& frame, Runtime* host)
{
    if (sk_set_ == DftbSkSet::ThreeOb)
        workspace_ = std::make_shared<Molecular>(frame, host, *this);
    if (workspace_ && workspace_->lattice && !mesh_)
        workspace_->prepare_geometry(frame, *this);
}

void DFTB3::destroy(const DestroyContext& ctx)
{
    if (workspace_ && ctx.runtime.exec.runtime)
        workspace_->driver.destroy_on(*ctx.runtime.exec.runtime);
    workspace_.reset();
}

double DFTB3::molecular(Frame& f, bool want_forces, bool accumulate, const LaunchContext* launch_ctx)
{
    std::optional<Molecular> local;
    if (!accumulate)
    {
        local.emplace(f, nullptr, *this);
    }
    else if (!workspace_)
    {
        throw std::logic_error("DFTB3: build before molecular launch");
    }
    auto& w = local ? *local : *workspace_;
    std::optional<FramePairs> snapshot;
    std::optional<internal::DftbImages> rows;
    if (mesh_)
    {
        const double reach = neighbor_cutoff() / w.to_angstrom;
        const double scale = w.to_angstrom * units::kAngstromInBohr;
        if (launch_ctx)
        {
            rows.emplace(*launch_ctx, reach, scale);
        }
        else
        {
            rows.emplace(snapshot.emplace(f, reach, NeighborListMode::Full).context(), reach, scale);
        }
    }
    const auto* images = rows ? &*rows : nullptr;
    const double rep = w.prepare_geometry(f, *this, images);
    mutable_scc_iterations_() = static_cast<int>(w.driver.run_nested(w.host->context(), w.host->frame(), max_iter()));
    scc_residual_ = w.residual;
    if (!w.driver.converged())
        throw std::runtime_error("DFTB3: SCC did not converge; raise max_iter or lower the mixing fraction");
    e2_ = w.kernel.second_order_energy(w.q) * units::kHartreeInEv;
    e3_ = w.kernel.third_order_energy(w.q) * units::kHartreeInEv;
    const double band = w.mesh ? w.mesh->band_energy() : internal::trace_product(w.p, w.h0);
    set_energy_ev_((band + rep) * units::kHartreeInEv + e2_ + e3_);
    mutable_charges_().resize(w.q.size());
    std::ranges::transform(w.q, mutable_charges_().begin(), std::negate{});
    w.publish(f, want_forces, accumulate, images);
    return energy_ev_() * w.from_ev;
}
} // namespace ATV::cpu::semiempirical
