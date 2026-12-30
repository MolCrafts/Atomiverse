#include "atomiverse/cpu/scf/internal/gks.h"
#include "ao_transform.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/scf/internal/xc_density.h"
#include "atomiverse/electronic/vwn5_endpoint.h"
#include "energy_sum.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <omp.h>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu::scf::internal
{
namespace
{
// Row-major square products via (AB)^T = B^T A^T. For occupied vectors
// stored as the rows of U†, contract only the first occupied rows.
void product(ComplexMatrix& out, const ComplexMatrix& a, const ComplexMatrix& b, std::optional<int> occupied = {})
{
    const int n = static_cast<int>(a.shape()[0]);
    const int k = occupied.value_or(n);
    constexpr double one[2] = {1, 0};
    constexpr double zero[2] = {};
    zgemm_("N", occupied ? "C" : "N", &n, &n, &k, one, reinterpret_cast<const double*>(b.data()), &n,
           reinterpret_cast<const double*>(a.data()), &n, zero, reinterpret_cast<double*>(out.data()), &n);
}
} // namespace

GksCycle::GksCycle(const Frame& frame, BasisSet basis, int charge, const ComplexMatrix* seed,
                   const MulticollinearPbe* pbe)
    : pbe_(pbe), ints_(frame, basis, charge, false, {}, {}, false, true), coulomb_(ints_.view(), 4000., 1e-16)
{
    const int n = ints_.n_basis;
    const int d = 2 * n;
    if (ints_.n_electrons < 1 || ints_.n_electrons > d)
    {
        throw std::invalid_argument("GKS: electron count outside the spinor space");
    }
    h_ = block_diag_real(ints_.Hcore);
    if (seed)
    {
        if (seed->shape() != h_.shape())
        {
            throw std::invalid_argument("GKS: initial density must have twice the spatial AO dimension");
        }
        const double electrons = real_trace_ji(block_diag_real(ints_.S), *seed);
        if (!std::isfinite(electrons) || std::abs(electrons - ints_.n_electrons) > 1e-7)
        {
            throw std::invalid_argument("GKS: initial density trace with overlap must equal the electron count");
        }
        next_ = *seed;
    }
    for (auto* a : {&result_.density, &result_.vxc, &result_.veff})
    {
        a->resize(h_.shape());
    }
    const auto view = ints_.view();
    const auto atoms = view.elemental_atoms();
    grid_ = MolecularGrid(atoms.data(), static_cast<int>(atoms.size()), GridLevel::Fine);
    const int nc = view.n_ao_cart();
    ao_.build(grid_, view.shells, nc, pbe_ != nullptr);
    workers_.resize(omp_get_max_threads());
    for (auto& p : pauli_)
    {
        p.resize(ints_.S.shape());
    }
    if (ints_.spherical())
    {
        transform_work_.resize({ints_.c2s.shape()[1], ints_.c2s.shape()[0]});
        for (auto& p : cart_)
            p.resize({static_cast<std::size_t>(nc), static_cast<std::size_t>(nc)});
        for (auto& p : potential_)
            p.resize(ints_.S.shape());
    }
    for (auto& w : workers_)
    {
        for (auto& v : w.potential)
        {
            v.resize({static_cast<std::size_t>(nc), static_cast<std::size_t>(nc)});
        }
        w.compact.resize(static_cast<std::size_t>(nc) * nc);
        w.product.resize(static_cast<std::size_t>(nc) * XCGridBasis::kBlockSize);
    }
}

// Fixed-density evaluation needs neither the metric inverse nor the history.
void GksCycle::prepare_scf()
{
    const auto d = h_.shape()[0];
    x_ = block_diag_real(linalg::build_orthogonalization_matrix(ints_.S));
    for (auto* a : {&f_, &tmp_, &projector_})
    {
        a->resize(h_.shape());
    }
    for (int i = 0; i < depth; ++i)
    {
        history_[i].resize(h_.shape());
        errors_[i].resize(h_.shape());
    }
    gram_.resize({depth, depth});
    mixer_.emplace(depth);
    eval_.resize(d);
    work_.resize(h_.size() + 2 * d);
    rwork_.resize(1 + 5 * d + 2 * h_.size());
    iwork_.resize(3 + 5 * d);
    if (next_.size() == 0)
    {
        next_.resize(h_.shape());
        product(tmp_, x_, h_);
        product(f_, tmp_, x_);
        diagonalize();
        density();
    }
}

void GksCycle::evaluate_lsda(const XCGridBasis::Block& block, Workspace& w, EnergySum& sum) const
{
    auto& v = w.values;
    const int ng = block.ng;
    // Eigenvalues of (n I + m.sigma)/2. Differentiate the norm
    // only away from the unpolarized limit. Reuse rho as w*dE/dP.
    namespace xc = ATV::electronic::internal;
    using Batch = xsimd::batch<double>;
    constexpr int width = Batch::size;
    // For a pure spinor, n and |m| agree up to rounding in the contractions
    // and norm. Exchange amplifies a spurious minority density by its cube root.
    constexpr double spin_roundoff = 4 * std::numeric_limits<double>::epsilon();
    for (int g = 0; g < ng;)
    {
        // Evaluate the same three VWN channels across independent grid points.
        // Keep the signed continuation, vacuum test and tail on the scalar path.
        if (g <= ng - width)
        {
            const auto n = Batch::load_unaligned(v[0].data() + g);
            const auto x = Batch::load_unaligned(v[1].data() + g);
            const auto y = Batch::load_unaligned(v[2].data() + g);
            const auto z = Batch::load_unaligned(v[3].data() + g);
            const auto norm = xsimd::sqrt(x * x + y * y + z * z);
            const auto up = 0.5 * (n + norm);
            const auto down = 0.5 * (n - norm);
            if (xsimd::all((down > spin_roundoff * up) & (down >= Batch(xc::kSpinDensityFloor)) &
                           (up + down >= Batch(xc::kXcVacuumDensity))))
            {
                Batch va;
                Batch vb;
                const auto ec = xc::VwnSpinBlend<Batch>::correlation<true>(up, down, va, vb);
                constexpr double cx = -xc::kSlaterExchange * xc::kCubeRootTwo;
                const auto exa = cx * xsimd::cbrt(up);
                const auto exb = cx * xsimd::cbrt(down);
                va += (4.0 / 3.0) * exa;
                vb += (4.0 / 3.0) * exb;
                std::array<double, width> weights;
                std::array<double, width> energy;
                ((up + down) * ec + up * exa + down * exb).store_unaligned(energy.data());
                for (int lane = 0; lane < width; ++lane)
                {
                    weights[lane] = grid_.points[block.g0 + g + lane].weight;
                    sum.add(weights[lane] * energy[lane]);
                }
                const auto half = 0.5 * Batch::load_unaligned(weights.data());
                const auto magnetic = norm >= Batch(1e-20);
                const auto scale =
                    xsimd::select(magnetic, half * (va - vb), Batch(0.0)) / xsimd::select(magnetic, norm, Batch(1.0));
                (half * (va + vb)).store_unaligned(v[0].data() + g);
                (scale * x).store_unaligned(v[1].data() + g);
                (scale * y).store_unaligned(v[2].data() + g);
                (scale * z).store_unaligned(v[3].data() + g);
                g += width;
                continue;
            }
        }
        const double s = std::sqrt(v[1][g] * v[1][g] + v[2][g] * v[2][g] + v[3][g] * v[3][g]);
        double a = 0.5 * (v[0][g] + s);
        double beta = 0.5 * (v[0][g] - s);
        if (std::abs(beta) <= spin_roundoff * a)
        {
            a = v[0][g];
            beta = 0.;
        }
        const double weight = grid_.points[block.g0 + g].weight;
        xc::LsdaPoint point{};
        if (!xc::ProjectedSpinDensity(a, beta).vacuum())
        {
            point = xc::signed_lsda_point(a, beta);
        }
        sum.add(weight * point.energy_density);
        v[0][g] = 0.5 * weight * (point.vrho_alpha + point.vrho_beta);
        const double scale = s < 1e-20 ? 0. : 0.5 * weight * (point.vrho_alpha - point.vrho_beta) / s;
        for (int k = 1; k < 4; ++k)
        {
            v[k][g] *= scale;
        }
        ++g;
    }
}

void GksCycle::evaluate_pbe(const XCGridBasis::Block& block, Workspace& w, EnergySum& sum) const
{
    auto& v = w.values;
    const int ng = block.ng;
    for (int g = 0; g < ng; ++g)
    {
        MulticollinearPbe::Fields rho{};
        for (int k = 0; k < 4; ++k)
        {
            rho[k][0] = v[k][g];
            for (int d = 0; d < 3; ++d)
                rho[k][d + 1] = w.gradients[k][d * ng + g];
        }
        const auto point = pbe_->evaluate(rho);
        const double weight = grid_.points[block.g0 + g].weight;
        sum.add(weight * point.energy_density);
        // X = w (v_rho phi / 2 + v_grad . grad phi). Add both
        // derivatives of the AO product via phi^T X + X^T phi below.
        for (int k = 0; k < 4; ++k)
        {
            v[k][g] = 0.5 * weight * point.potential[k][0];
            for (int d = 0; d < 3; ++d)
                w.gradients[k][d * ng + g] = weight * point.potential[k][d + 1];
        }
    }
}

template <bool Gga>
void GksCycle::integrate_block(const XCGridBasis::Block& block, Workspace& w, EnergySum& sum) const
{
    const auto& fields = ints_.spherical() ? cart_ : pauli_;
    const int m = static_cast<int>(block.ao.size());
    const int ng = block.ng;
    if (m == 0 || ng == 0)
    {
        return;
    }
    const auto* phi = block.phi.data();
    const double* dao[] = {block.dx.data(), block.dy.data(), block.dz.data()};
    auto& v = w.values;
    for (int k = 0; k < 4; ++k)
    {
        for (int j = 0; j < m; ++j)
        {
            for (int i = 0; i < m; ++i)
            {
                w.compact[i + m * j] = fields[k](block.ao[i], block.ao[j]);
            }
        }
        contract_xc_density(ng, m, phi, dao, w.compact.data(), w.product.data(), v[k].data(),
                            Gga ? w.gradients[k].data() : nullptr, nullptr);
    }
    if constexpr (Gga)
    {
        evaluate_pbe(block, w, sum);
    }
    else
    {
        evaluate_lsda(block, w, sum);
    }
    for (int k = 0; k < 4; ++k)
    {
        for (int i = 0; i < m; ++i)
        {
            for (int g = 0; g < ng; ++g)
            {
                const int index = i * ng + g;
                double value = phi[index] * v[k][g];
                if constexpr (Gga)
                {
                    for (int d = 0; d < 3; ++d)
                        value += dao[d][index] * w.gradients[k][d * ng + g];
                }
                w.product[index] = value;
            }
        }
        linalg::internal::gemm('T', 'N', m, m, ng, 1., phi, ng, w.product.data(), ng, 0., w.compact.data(), m);
        for (int j = 0; j < m; ++j)
        {
            for (int i = 0; i <= j; ++i)
            {
                w.potential[k](block.ao[i], block.ao[j]) += w.compact[i + m * j] + (Gga ? w.compact[j + m * i] : 0.);
            }
        }
    }
}

void GksCycle::integrate()
{
    for (auto& w : workers_)
    {
        for (auto& v : w.potential)
        {
            v.fill(0.);
        }
        w.energy = 0;
    }
    const int threads = static_cast<int>(workers_.size());
#pragma omp parallel num_threads(threads)
    {
        auto& w = workers_[omp_get_thread_num()];
        EnergySum sum;
#pragma omp for schedule(static)
        for (const auto& block : ao_.blocks)
        {
            if (pbe_)
            {
                integrate_block<true>(block, w, sum);
            }
            else
            {
                integrate_block<false>(block, w, sum);
            }
        }
        w.energy = sum.value();
    }
    EnergySum total;
    for (const auto& w : workers_)
    {
        total.add(w.energy);
    }
    result_.exc = total.value();
    for (int k = 0; k < 4; ++k)
    {
        auto& v = workers_.front().potential[k];
        for (int j = 0; j < ao_.n_basis; ++j)
        {
            for (int i = 0; i <= j; ++i)
            {
                for (int t = 1; t < threads; ++t)
                {
                    v(i, j) += workers_[t].potential[k](i, j);
                }
                v(j, i) = v(i, j);
            }
        }
        if (ints_.spherical())
        {
            transform_ao_matrix(v, xt::transpose(ints_.c2s), transform_work_, potential_[k]);
        }
    }
}

void GksCycle::fock()
{
    auto& p = result_.density;
    std::swap(p, next_);
    const int n = ints_.n_basis;
    // Only symmetric parts survive contraction against real phi_i phi_j.
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            const auto ab = p(i, j + n) + p(j, i + n);
            pauli_[0](i, j) = p(i, j).real() + p(i + n, j + n).real();
            pauli_[1](i, j) = ab.real();
            pauli_[2](i, j) = -ab.imag();
            pauli_[3](i, j) = p(i, j).real() - p(i + n, j + n).real();
        }
    }
    const auto& hartree = coulomb_.step(pauli_[0]);
    if (ints_.spherical())
    {
        for (int k = 0; k < 4; ++k)
        {
            transform_ao_matrix(pauli_[k], ints_.c2s, transform_work_, cart_[k]);
        }
    }
    integrate();
    const auto& v = ints_.spherical() ? potential_ : workers_.front().potential;
    auto& xc = result_.vxc;
    EnergySum coulomb;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            xc(i, j) = v[0](i, j) + v[3](i, j);
            xc(i + n, j + n) = v[0](i, j) - v[3](i, j);
            xc(i, j + n) = {v[1](i, j), -v[2](i, j)};
            xc(i + n, j) = std::conj(xc(i, j + n));
            coulomb.add(hartree(i, j) * pauli_[0](j, i));
        }
    }
    std::copy_n(xc.data(), xc.size(), result_.veff.data());
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            result_.veff(i, j) += hartree(i, j);
            result_.veff(i + n, j + n) += hartree(i, j);
        }
    }
    result_.energy = ints_.V_nuc + real_trace_ji(h_, p) + 0.5 * coulomb.value() + result_.exc;
    delta_ = std::abs(result_.energy - previous_);
    previous_ = result_.energy;
}

void GksCycle::mix()
{
    for (std::size_t i = 0; i < h_.size(); ++i)
    {
        f_.data()[i] = h_.data()[i] + result_.veff.data()[i];
    }
    product(tmp_, x_, f_);
    product(f_, tmp_, x_);
    // The input guess need not be a projector. From the first update on,
    // ||[F',P']||_F / sqrt(2) is exactly ||F'_vo||_F in the MO basis.
    if (!std::isfinite(delta_))
    {
        return;
    }
    product(tmp_, f_, projector_);
    auto& error = errors_[slot_];
    const int d = 2 * ints_.n_basis;
    for (int i = 0; i < d; ++i)
    {
        for (int j = 0; j < d; ++j)
        {
            error(i, j) = tmp_(i, j) - std::conj(tmp_(j, i));
        }
    }
    std::copy_n(f_.data(), f_.size(), history_[slot_].data());
    // Only the replaced residual changes the Gram matrix.
    count_ = std::min(count_ + 1, depth);
    for (int i = 0; i < count_; ++i)
    {
        double sum = 0;
        for (std::size_t k = 0; k < f_.size(); ++k)
        {
            sum += std::real(std::conj(error.data()[k]) * errors_[i].data()[k]);
        }
        gram_(slot_, i) = gram_(i, slot_) = sum;
    }
    gradient_ = std::sqrt(0.5 * gram_(slot_, slot_));
    slot_ = (slot_ + 1) % depth;
    if (count_ < 2)
    {
        return;
    }
    if (!mixer_)
        throw std::logic_error("GKS: prepare_scf required for mixing");
    const auto weights = mixer_->solve(gram_, count_);
    f_.fill(0.);
    for (int i = 0; i < count_; ++i)
    {
        for (std::size_t k = 0; k < f_.size(); ++k)
        {
            f_.data()[k] += weights[i] * history_[i].data()[k];
        }
    }
}

void GksCycle::diagonalize()
{
    // Column-major LAPACK sees F'^T = conj(F'), leaving U† in row-major f_.
    const int d = 2 * ints_.n_basis;
    const int nw = static_cast<int>(work_.size());
    const int nr = static_cast<int>(rwork_.size());
    const int ni = static_cast<int>(iwork_.size());
    int info = 0;
    zheevd_("V", "L", &d, reinterpret_cast<double*>(f_.data()), &d, eval_.data(),
            reinterpret_cast<double*>(work_.data()), &nw, rwork_.data(), &nr, iwork_.data(), &ni, &info);
    if (info != 0)
    {
        throw std::runtime_error("GKS: Hermitian diagonalization failed");
    }
}

void GksCycle::density()
{
    product(projector_, f_, f_, ints_.n_electrons);
    product(tmp_, x_, projector_);
    product(next_, tmp_, x_);
    hermitize(next_);
}
} // namespace ATV::cpu::scf::internal
