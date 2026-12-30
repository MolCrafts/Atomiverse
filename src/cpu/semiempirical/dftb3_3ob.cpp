#include "td_dftb.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"
#include "atomiverse/cpu/semiempirical/internal/factored_orbitals.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"
#include "atomiverse/cpu/semiempirical/internal/scc_stages.h"
#include "atomiverse/cpu/semiempirical/scc_method.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
#include <utility>

namespace ATV::cpu::semiempirical
{

struct DFTB3::Molecular
{
    int n, m;
    std::vector<int> species, offset;
    std::vector<const basis_data::Dftb3obElement*> el;
    std::vector<double> u, du, x, y, bz, dist, q, next, diag, v, ao_shift;
    linalg::RealMatrix h0, s, h, p;
    internal::Dftb3Scc kernel;
    std::unique_ptr<internal::Dftb3Lattice> lattice;
    internal::ChargeMixer mixer;
    int occ;
    int orbital_count;
    linalg::RealVector eps;
    std::unique_ptr<internal::FactoredOrbitals> eigen;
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
              for (int j = 0; j < m; ++j)
              {
                  for (int i = 0; i < m; ++i)
                      h(i, j) = h0(i, j) + s(i, j) * (ao_shift[i] + ao_shift[j]);
              }
          }},
         {scc::Phase::diagonalize, "scc_diagonalize",
          [this] {
              // H is rebuilt at each shift. Reuse it for the occupied orbitals
              // and any virtual columns needed by the response.
              eigen->diagonalize(h, eps, [this](const auto&) { return orbital_count; });
              eigen->backtransform(h, orbital_count);
              internal::build_density(h, m, occ, 2, p);
          }},
         {scc::Phase::charges, "scc_charges",
          [this] {
              internal::ps_diagonal(p, s, m, diag);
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

    Molecular(Frame& f, Runtime* parent, double beta, DftbBoundary boundary, bool need_forces)
        : n(f.nlocal()), species(n), offset(n + 1), el(n), u(n), du(n), x(n), y(n), bz(n),
          dist(boundary == DftbBoundary::cluster ? static_cast<size_t>(n) * n : 0), q(n), next(n), v(n), kernel(n),
          mixer(beta, 6), occ(bind_atoms(f)), orbital_count(occ), host(parent)
    {
        if (boundary == DftbBoundary::lattice)
            lattice = std::make_unique<internal::Dftb3Lattice>(n);
        m = offset.back();
        eigen = std::make_unique<internal::FactoredOrbitals>(m);
        eps.resize({static_cast<std::size_t>(m)});
        if (need_forces)
        {
            force = std::make_unique<internal::ForceScratch3ob>(m, occ);
            for (auto& axis : forces)
                axis.resize(n);
        }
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
        diag.resize(m);
        ao_shift.resize(m);
        const auto count = static_cast<std::size_t>(m);
        for (auto* matrix : {&h0, &s, &h, &p})
            matrix->resize({count, count});
        mixer.reset(n, beta);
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

    double prepare_geometry(Frame& f, const DFTB3& method, const std::array<double, 96>& derivatives)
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
        if (lattice)
        {
            const Box box(f.box.cell() * (to_angstrom * units::kAngstromInBohr), f.box.periodic());
            return lattice->refresh(box, species, offset, u, du, x, y, bz, h0, s, kernel, method.hydrogen_damping());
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

    std::pair<double, int> solve(Frame& f, const DFTB3& method, const std::array<double, 96>& derivatives)
    {
        const double rep = prepare_geometry(f, method, derivatives);
        eigen->factor(s);
        const auto iterations = driver.run_nested(host->context(), host->frame(), method.max_iter());
        return {rep, static_cast<int>(iterations)};
    }

    void require_convergence() const
    {
        if (!driver.converged())
            throw std::runtime_error("DFTB3: SCC did not converge; raise max_iter or lower the mixing fraction");
    }

    void publish(Frame& f, bool want_forces, bool accumulate)
    {
        if (want_forces)
        {
            for (auto& axis : forces)
                std::ranges::fill(axis, 0.);
            internal::analytic_forces_3ob(*force, n, m, occ, el, offset, species, x, y, bz, q, h, eps, forces[0].data(),
                                          forces[1].data(), forces[2].data(), true, nullptr, 0, &kernel, v, p,
                                          lattice.get());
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
    if (sk_set_ != DftbSkSet::ThreeOb)
        return;
    workspace_ = std::make_shared<Molecular>(frame, host, mix_beta(), boundary_, true);
    if (workspace_->lattice)
        workspace_->prepare_geometry(frame, *this, require_derivatives_(frame));
}

void DFTB3::destroy(const DestroyContext& ctx)
{
    if (workspace_ && ctx.runtime.exec.runtime)
        workspace_->driver.destroy_on(*ctx.runtime.exec.runtime);
    workspace_.reset();
}

double DFTB3::molecular(Frame& f, const std::array<double, 96>& derivatives, bool want_forces, bool accumulate)
{
    std::optional<Molecular> local;
    if (!accumulate)
    {
        local.emplace(f, nullptr, mix_beta(), boundary_, want_forces);
    }
    else if (!workspace_)
    {
        throw std::logic_error("DFTB3: build before molecular launch");
    }
    auto& w = local ? *local : *workspace_;
    const auto [rep, iterations] = w.solve(f, *this, derivatives);
    mutable_scc_iterations_() = iterations;
    scc_residual_ = w.residual;
    w.require_convergence();
    e2_ = w.kernel.second_order_energy(w.q) * units::kHartreeInEv;
    e3_ = w.kernel.third_order_energy(w.q) * units::kHartreeInEv;
    set_energy_ev_((internal::trace_product(w.p, w.h0) + rep) * units::kHartreeInEv + e2_ + e3_);
    mutable_charges_().resize(w.q.size());
    std::ranges::transform(w.q, mutable_charges_().begin(), std::negate{});
    w.publish(f, want_forces, accumulate);
    return energy_ev_() * w.from_ev;
}

TdDftbResult DFTB3::td_casida(const Frame& frame, int n_states, int n_occ_window, int n_virt_window) const
{
    if (sk_set_ != DftbSkSet::ThreeOb || boundary_ != DftbBoundary::cluster)
        throw std::invalid_argument("DFTB3::td_casida requires a ThreeOb cluster");
    const auto& derivatives = require_derivatives_(frame);
    Frame whole = units::needs_conversion(frame, "electronic") ? units::convert(frame, "electronic") : Frame(frame);
    const cpu::internal::OpenPositions open(whole);
    Molecular w(whole, nullptr, mix_beta(), boundary_, false);
    TdDftbResult out;
    out.n_atoms = w.n;
    internal::select_casida_pairs(out, n_states, w.occ, w.m, n_occ_window, n_virt_window);
    w.orbital_count = out.pair_virt.back() + 1;
    w.solve(whole, *this, derivatives);
    w.require_convergence();
    auto kernel = w.kernel.molecular_hessian(w.q);
    for (double& value : kernel)
        value *= units::kHartreeInEv;
    const linalg::RealVector eps_ev = w.eps * units::kHartreeInEv;
    internal::solve_real_casida(out, n_states, whole, w.offset, w.s, w.h, eps_ev, kernel);
    return out;
}
} // namespace ATV::cpu::semiempirical
