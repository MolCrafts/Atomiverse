#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"
#include "atomiverse/cpu/semiempirical/scc_method.h"

namespace ATV::cpu::semiempirical {

void DFTB3::molecular(Frame& f, bool want_forces, bool accumulate,
                      Runtime* host) {
    const int n = f.nlocal();
    const auto z = f.span(kAtom_atomic_number);
    std::vector<int> species(z.data(), z.data() + n), offset(n + 1);
    std::vector<const basis_data::Dftb3obElement*> el(n);
    std::vector<double> u(n), du(n), x(n), y(n), bz(n),
        dist(static_cast<size_t>(n) * n);
    const auto source_x = f.span(kAtom_x);
    const auto source_y = f.span(kAtom_y);
    const auto source_z = f.span(kAtom_z);
    int electrons = 0;
    for (int a = 0; a < n; ++a) {
        el[a] = &internal::element_3ob(z[a]);
        offset[a + 1] = offset[a] + el[a]->n_ao;
        electrons += static_cast<int>(el[a]->n_val);
        u[a] = el[a]->hubbard_u;
        du[a] = hubbard_du_ha[z[a]];
        x[a] = source_x[a] * units::kAngstromInBohr;
        y[a] = source_y[a] * units::kAngstromInBohr;
        bz[a] = source_z[a] * units::kAngstromInBohr;
    }
    if (electrons % 2)
        throw std::invalid_argument(
            "DFTB3: closed shell requires even electron count");
    const int m = offset.back(), occ = electrons / 2;
    linalg::RealMatrix h0 = xt::zeros<double>({m, m}), s = h0, h = h0, p = h0;
    double rep = 0;
    for (int a = 0; a < n; ++a) {
        for (int i = offset[a]; i < offset[a + 1]; ++i) {
            h0(i, i) = i == offset[a] ? el[a]->e_s : el[a]->e_p;
            s(i, i) = 1;
        }
        for (int b = a + 1; b < n; ++b) {
            const double dx = x[b] - x[a], dy = y[b] - y[a], dz = bz[b] - bz[a];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            dist[a * species.size() + b] = dist[b * species.size() + a] = r;
            if (!std::isfinite(r))
                throw std::invalid_argument("DFTB3: nonfinite distance");
            if (r > internal::sk_cutoff_3ob(z[a], z[b]))
                continue;
            internal::fill_sk_block_3ob(*el[a], *el[b], z[a], z[b], dx, dy, dz,
                                        r, h0, s, offset[a], offset[b]);
            rep += internal::rep_3ob(internal::pair_3ob(z[a], z[b]), r);
        }
    }
    internal::Dftb3Scc kernel(std::move(u), std::move(du), std::move(dist),
                              species);
    internal::ChargeMixer mixer(mix_beta, 6);
    mixer.reset(n, mix_beta);
    linalg::GeneralizedEigenSolver eigen(m);
    std::vector<double> q(n), next(n), diag(m), v(n), ao_shift(m);
    SccDriver driver;
    const auto result = driver.solve(
        host, max_scc, scc_tol,
        [&] {
            kernel.molecular_potential(q, v);
            for (int a = 0; a < n; ++a)
                std::fill(ao_shift.begin() + offset[a],
                          ao_shift.begin() + offset[a + 1], 0.5 * v[a]);
            for (int j = 0; j < m; ++j)
                for (int i = 0; i < m; ++i)
                    h(i, j) = h0(i, j) + s(i, j) * (ao_shift[i] + ao_shift[j]);
        },
        [&] {
            eigen.solve(h, s);
            internal::build_density(eigen.eigenvectors(), m, occ, 2, p);
        },
        [&] {
            internal::ps_diagonal(p, s, m, diag);
            double residual = 0;
            for (int a = 0; a < n; ++a) {
                next[a] = -el[a]->n_val;
                for (int i = offset[a]; i < offset[a + 1]; ++i)
                    next[a] += diag[i];
                residual = std::max(residual, std::abs(next[a] - q[a]));
            }
            driver.set_residual(residual);
        },
        [&] { q = next; }, [&] { q = mixer.next(q, next); });
    scc_iterations_ = result.iterations;
    scc_residual_ = result.residual;
    if (!result.converged)
        throw std::runtime_error(
            "DFTB3: SCC did not converge; raise max_scc or lower mix_beta");
    e2_ = kernel.second_order_energy(q) * units::kHartreeInEv;
    e3_ = kernel.third_order_energy(q) * units::kHartreeInEv;
    energy_ = (internal::trace_product(p, h0) + rep) * units::kHartreeInEv + e2_
              + e3_;
    if (want_forces) {
        auto fx = f.span(kAtom_fx), fy = f.span(kAtom_fy),
             fz = f.span(kAtom_fz);
        if (!accumulate)
            for (auto col : {fx, fy, fz})
                std::fill_n(col.data(), n, 0.);
        internal::analytic_forces_3ob(
            n, m, occ, el, offset, species, x, y, bz, q, eigen.eigenvectors(),
            eigen.eigenvalues(), fx.data(), fy.data(), fz.data(), true, nullptr,
            0, &kernel, v, p);
    }
    auto charge = f.span(kAtom_charge);
    for (int a = 0; a < n; ++a)
        charge[a] = -q[a];
}
} // namespace ATV::cpu::semiempirical
