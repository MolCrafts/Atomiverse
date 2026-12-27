#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"
#include "atomiverse/cpu/semiempirical/internal/scc_stages.h"
#include "atomiverse/cpu/semiempirical/scc_method.h"
#include <optional>

namespace ATV::cpu::semiempirical {

struct DFTB3::Molecular {
    int n, m, occ;
    std::vector<int> species, offset;
    std::vector<const basis_data::Dftb3obElement*> el;
    std::vector<double> u, du, x, y, bz, dist, q, next, diag, v, ao_shift;
    linalg::RealMatrix h0, s, h, p;
    internal::Dftb3Scc kernel;
    internal::ChargeMixer mixer;
    std::optional<linalg::GeneralizedEigenSolver> eigen;
    std::optional<internal::ForceScratch3ob> force;
    double residual = 0, tolerance = 0;
    internal::SccResidual criterion{residual, tolerance};
    std::array<internal::SccStep, 5> stages{
        {{scc::Phase::shift, "scc_shift",
          [this] {
              kernel.molecular_potential(q, v);
              for (int a = 0; a < n; ++a)
                  std::fill(ao_shift.begin() + offset[a],
                            ao_shift.begin() + offset[a + 1], 0.5 * v[a]);
              for (int j = 0; j < m; ++j)
                  for (int i = 0; i < m; ++i)
                      h(i, j) =
                          h0(i, j) + s(i, j) * (ao_shift[i] + ao_shift[j]);
          }},
         {scc::Phase::diagonalize, "scc_diagonalize",
          [this] {
              eigen->solve(h, s);
              internal::build_density(eigen->eigenvectors(), m, occ, 2, p);
          }},
         {scc::Phase::charges, "scc_charges",
          [this] {
              internal::ps_diagonal(p, s, m, diag);
              double residual = 0;
              for (int a = 0; a < n; ++a) {
                  next[a] = -el[a]->n_val;
                  for (int i = offset[a]; i < offset[a + 1]; ++i)
                      next[a] += diag[i];
                  residual = std::max(residual, std::abs(next[a] - q[a]));
              }
              this->residual = residual;
          }},
         {scc::Phase::mix, "scc_mix",
          [this] { q = criterion.accepts() ? next : mixer.next(q, next); }},
         {scc::Phase::check, "scc_check", {}}}};
    std::optional<Runtime> standalone;
    Runtime* host;
    SccDriver driver;

    Molecular(Frame& f, Runtime* parent, double beta)
        : n(f.nlocal()), species(n), offset(n + 1), el(n), u(n), du(n), x(n),
          y(n), bz(n), dist(static_cast<size_t>(n) * n), q(n), next(n), v(n),
          kernel(n), mixer(beta, 6), host(parent) {
        const auto z = f.span(kAtom_atomic_number);
        int electrons = 0;
        for (int a = 0; a < n; ++a) {
            el[a] = &internal::element_3ob(z[a]);
            offset[a + 1] = offset[a] + el[a]->n_ao;
            electrons += static_cast<int>(el[a]->n_val);
            u[a] = el[a]->hubbard_u;
            species[a] = z[a];
        }
        if (electrons % 2)
            throw std::invalid_argument(
                "DFTB3: closed shell requires even electron count");

        m = offset.back();
        occ = electrons / 2;
        eigen.emplace(m);
        force.emplace(m, occ);
        diag.resize(m);
        ao_shift.resize(m);
        const auto count = static_cast<std::size_t>(m);
        for (auto* matrix : {&h0, &s, &h, &p})
            matrix->resize({count, count});
        mixer.reset(n, beta);
        for (int i = 0; i < 5; ++i)
            driver.on(static_cast<scc::Phase>(i)).add_ref(stages[i]);
        driver.add_criterion_ref(criterion);
        if (!host) {
            host = &standalone.emplace();
            host->init();
            host->set_frame(f);
        }
        driver.build_on(*host);
    }

    ~Molecular() { driver.destroy_on(*host); }

    double prepare_geometry(Frame& f, const DFTB3& method) {
        const auto z = f.span(kAtom_atomic_number);
        if (f.nlocal() != n
            || !std::equal(species.begin(), species.end(), z.data()))
            throw std::invalid_argument(
                "DFTB3: rebuild after changing molecular species");
        h0.fill(0.);
        s.fill(0.);
        std::fill(q.begin(), q.end(), 0.);
        mixer.reset(n, method.mix_beta);
        tolerance = method.scc_tol;
        const auto source_x = f.span(kAtom_x);
        const auto source_y = f.span(kAtom_y);
        const auto source_z = f.span(kAtom_z);
        for (int a = 0; a < n; ++a) {
            du[a] = method.hubbard_du_ha[z[a]];
            x[a] = source_x[a] * units::kAngstromInBohr;
            y[a] = source_y[a] * units::kAngstromInBohr;
            bz[a] = source_z[a] * units::kAngstromInBohr;
        }
        double rep = 0;
        for (int a = 0; a < n; ++a) {
            for (int i = offset[a]; i < offset[a + 1]; ++i) {
                h0(i, i) = i == offset[a] ? el[a]->e_s : el[a]->e_p;
                s(i, i) = 1;
            }
            for (int b = a + 1; b < n; ++b) {
                const double dx = x[b] - x[a], dy = y[b] - y[a],
                             dz = bz[b] - bz[a];
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                dist[a * species.size() + b] = dist[b * species.size() + a] = r;
                if (!std::isfinite(r))
                    throw std::invalid_argument("DFTB3: nonfinite distance");
                if (r > internal::sk_cutoff_3ob(z[a], z[b]))
                    continue;
                internal::fill_sk_block_3ob(*el[a], *el[b], z[a], z[b], dx, dy,
                                            dz, r, h0, s, offset[a], offset[b]);
                rep += internal::rep_3ob(internal::pair_3ob(z[a], z[b]), r);
            }
        }
        kernel.refresh(u, du, dist, species);
        return rep;
    }

    void publish(Frame& f, bool want_forces, bool accumulate) {
        if (want_forces) {
            auto fx = f.span(kAtom_fx), fy = f.span(kAtom_fy),
                 fz = f.span(kAtom_fz);
            if (!accumulate)
                for (auto col : {fx, fy, fz})
                    std::fill_n(col.data(), n, 0.);
            internal::analytic_forces_3ob(
                *force, n, m, occ, el, offset, species, x, y, bz, q,
                eigen->eigenvectors(), eigen->eigenvalues(), fx.data(),
                fy.data(), fz.data(), true, nullptr, 0, &kernel, v, p);
        }
        auto charge = f.span(kAtom_charge);
        for (int a = 0; a < n; ++a)
            charge[a] = -q[a];
    }
};

void DFTB3::build(const BuildContext& ctx) {
    if (sk_set == DftbSkSet::ThreeOb)
        workspace_ = std::make_shared<Molecular>(
            ctx.frame, ctx.runtime.exec.runtime, mix_beta);
}

void DFTB3::destroy(const DestroyContext&) { workspace_.reset(); }

void DFTB3::molecular(Frame& f, bool want_forces, bool accumulate,
                      Runtime* host) {
    std::optional<Molecular> local;
    if (!accumulate)
        local.emplace(f, host, mix_beta);
    else if (!workspace_)
        throw std::logic_error("DFTB3: build before molecular launch");
    auto& w = local ? *local : *workspace_;
    const double rep = w.prepare_geometry(f, *this);
    scc_iterations_ =
        w.driver.run_nested(w.host->context(), w.host->frame(), max_scc);
    scc_residual_ = w.residual;
    if (!w.driver.converged())
        throw std::runtime_error(
            "DFTB3: SCC did not converge; raise max_scc or lower mix_beta");
    e2_ = w.kernel.second_order_energy(w.q) * units::kHartreeInEv;
    e3_ = w.kernel.third_order_energy(w.q) * units::kHartreeInEv;
    energy_ = (internal::trace_product(w.p, w.h0) + rep) * units::kHartreeInEv
              + e2_ + e3_;
    w.publish(f, want_forces, accumulate);
}
} // namespace ATV::cpu::semiempirical
