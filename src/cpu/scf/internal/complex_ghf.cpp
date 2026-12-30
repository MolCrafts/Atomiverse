/// @file cpu/scf/internal/complex_ghf.cpp
/// @brief Complex spin-orbital GHF and X2C-1e core.
///
/// Contracted basis. The modified-Dirac block layout is the spin-orbital form
/// of the one in `dhf.cpp`, which is j-adapted.

#include "atomiverse/cpu/scf/internal/complex_ghf.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/internal/spinor_jk.h"
#include "atomiverse/cpu/scf/internal/x2c.h"
#include "atomiverse/cpu/scf/native_integrals.h"
#include "energy_sum.h"

namespace ATV::cpu::scf::internal
{
namespace
{

using Cplx = std::complex<double>;
using CMat = ComplexMatrix;
constexpr double one[] = {1., 0.};
constexpr double zero[] = {0., 0.};

double frobenius_re(const CMat& A, const CMat& B)
{
    const int n = static_cast<int>(A.shape(0));
    const int m = static_cast<int>(A.shape(1));
    double acc = 0.0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < m; ++j)
            acc += (std::conj(A(i, j)) * B(i, j)).real();
    }
    return acc;
}

/// ⟨∂_d g_a | 1/r | ∂_e g_b⟩ without −Z. Same four-term identity as
/// the spin-free pVp kernel, with independent Cartesian axes.
double pvp_prim_pair(const int a_ang[3], const int b_ang[3], double aa, double ab, double gamma, const double PA[3],
                     const double PB[3], const double PC[3], double K_AB, int d, int e)
{
    int a_plus[3] = {a_ang[0], a_ang[1], a_ang[2]};
    int b_plus[3] = {b_ang[0], b_ang[1], b_ang[2]};
    // NOLINTNEXTLINE(clang-analyzer-core.uninitialized.Assign): callers pass rows of fill_cart_comps
    a_plus[d] += 1;
    // NOLINTNEXTLINE(clang-analyzer-core.uninitialized.Assign): callers pass rows of fill_cart_comps
    b_plus[e] += 1;
    double acc = 4.0 * aa * ab * native::nuclear_prim(a_plus, b_plus, gamma, PA, PB, PC, K_AB);
    if (b_ang[e] > 0)
    {
        int b_minus[3] = {b_ang[0], b_ang[1], b_ang[2]};
        b_minus[e] -= 1;
        acc -=
            2.0 * aa * static_cast<double>(b_ang[e]) * native::nuclear_prim(a_plus, b_minus, gamma, PA, PB, PC, K_AB);
    }
    if (a_ang[d] > 0)
    {
        int a_minus[3] = {a_ang[0], a_ang[1], a_ang[2]};
        a_minus[d] -= 1;
        acc -=
            static_cast<double>(a_ang[d]) * 2.0 * ab * native::nuclear_prim(a_minus, b_plus, gamma, PA, PB, PC, K_AB);
        if (b_ang[e] > 0)
        {
            int b_minus[3] = {b_ang[0], b_ang[1], b_ang[2]};
            b_minus[e] -= 1;
            acc += static_cast<double>(a_ang[d] * b_ang[e]) *
                   native::nuclear_prim(a_minus, b_minus, gamma, PA, PB, PC, K_AB);
        }
    }
    return acc;
}

void spnucsp_block(const native::ShellBlock& A, const native::ShellBlock& B, const native::Atom* atoms, int natm,
                   double* out)
{
    int a_ang[kMaxNCart][3];
    int b_ang[kMaxNCart][3];
    fill_cart_comps(A.l, a_ang);
    fill_cart_comps(B.l, b_ang);
    const int na = A.n_cart;
    const int nb = B.n_cart;
    const int nab = na * nb;

    for (int p = 0; p < A.n_prim; ++p)
    {
        for (int q = 0; q < B.n_prim; ++q)
        {
            const double aa = A.alpha[p];
            const double ab = B.alpha[q];
            const double gamma = aa + ab;
            const double mu = aa * ab / gamma;
            const double R2 = (A.center[0] - B.center[0]) * (A.center[0] - B.center[0]) +
                              (A.center[1] - B.center[1]) * (A.center[1] - B.center[1]) +
                              (A.center[2] - B.center[2]) * (A.center[2] - B.center[2]);
            const double K_AB = std::exp(-mu * R2);
            const double cpq = A.coeff[p] * B.coeff[q];
            double PA[3];
            double PB[3];
            double P[3];
            for (int d = 0; d < 3; ++d)
            {
                P[d] = (aa * A.center[d] + ab * B.center[d]) / gamma;
                PA[d] = P[d] - A.center[d];
                PB[d] = P[d] - B.center[d];
            }
            for (int c = 0; c < natm; ++c)
            {
                if (atoms[c].Z == 0)
                    continue;
                double PC[3];
                for (int d = 0; d < 3; ++d)
                    PC[d] = P[d] - atoms[c].pos[d];
                const double mz = -static_cast<double>(atoms[c].Z);
                for (int ia = 0; ia < na; ++ia)
                {
                    for (int ib = 0; ib < nb; ++ib)
                    {
                        for (int d = 0; d < 3; ++d)
                        {
                            for (int e = 0; e < 3; ++e)
                            {
                                const double val =
                                    pvp_prim_pair(a_ang[ia], b_ang[ib], aa, ab, gamma, PA, PB, PC, K_AB, d, e);
                                out[(d * 3 + e) * nab + ia * nb + ib] += cpq * mz * val;
                            }
                        }
                    }
                }
            }
        }
    }
}

} // namespace

CMat zeros(int n, int m) { return xt::zeros<Cplx>({n, m}); }

CMat adjoint(const CMat& A)
{
    const int n = static_cast<int>(A.shape(0));
    const int m = static_cast<int>(A.shape(1));
    CMat B = zeros(m, n);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < m; ++j)
            B(j, i) = std::conj(A(i, j));
    }
    return B;
}

CMat mul(const CMat& A, const CMat& B)
{
    const int k = static_cast<int>(A.shape(1));
    if (static_cast<int>(B.shape(0)) != k)
        throw std::invalid_argument("complex_ghf: matrix product shape");
    return linalg::c_mul(A, B);
}

void hermitize(CMat& A)
{
    const int n = static_cast<int>(A.shape(0));
    for (int i = 0; i < n; ++i)
    {
        A(i, i) = Cplx{A(i, i).real(), 0.0};
        for (int j = i + 1; j < n; ++j)
        {
            const Cplx v = 0.5 * (A(i, j) + std::conj(A(j, i)));
            A(i, j) = v;
            A(j, i) = std::conj(v);
        }
    }
}

double real_trace_ji(const CMat& H, const CMat& P)
{
    const int n = static_cast<int>(H.shape(0));
    // Roundoff in the O(n²) terms can exceed the energy-change tolerance
    // and trigger extra direct Fock builds even at a stationary density.
    EnergySum acc;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            acc.add((H(i, j) * P(j, i)).real());
    }
    return acc.value();
}

GenEigen eigh_generalized(const CMat& H_in, const CMat& M_in, double tol)
{
    CMat H = H_in;
    CMat M = M_in;
    hermitize(H);
    hermitize(M);
    const int n = static_cast<int>(H.shape(0));
    std::vector<double> mw;
    CMat MV;
    linalg::eigh_hermitian(M, mw, MV);
    int nkeep = 0;
    for (double ev : mw)
    {
        if (ev > tol)
            ++nkeep;
    }
    if (nkeep != n)
    {
        double emin = mw.empty() ? 0.0 : mw.front();
        throw std::runtime_error("complex_ghf: metric eigenvalue " + std::to_string(emin) + " is at or below " +
                                 std::to_string(tol) + " — refusing a rank-deficient complex spinor metric");
    }
    CMat X = zeros(n, n);
    for (int k = 0; k < n; ++k)
    {
        const double inv = 1.0 / std::sqrt(mw[static_cast<std::size_t>(k)]);
        for (int i = 0; i < n; ++i)
            X(i, k) = MV(i, k) * inv;
    }
    CMat Hp = mul(adjoint(X), mul(H, X));
    hermitize(Hp);
    std::vector<double> ew;
    CMat Cp;
    linalg::eigh_hermitian(Hp, ew, Cp);
    GenEigen out;
    out.w = std::move(ew);
    out.V = mul(X, Cp);
    return out;
}

void pulay(std::span<const CMat> fock, std::span<const CMat> error, CMat& out)
{
    constexpr int capacity = HermitianDiis::window + 1;
    if (fock.empty() || fock.size() != error.size() || fock.size() > HermitianDiis::window)
        throw std::invalid_argument("Pulay: invalid history length");
    if (out.shape(0) != out.shape(1))
        throw std::invalid_argument("Pulay: expected a square output matrix");
    const int m = static_cast<int>(fock.size());
    const int n = m + 1;
    // Same bordered system as linalg::pulay_coefficients, with bounded LAPACK
    // storage. An absolute pivot cutoff would discard small independent errors.
    double matrix[capacity * capacity]{};
    double rhs[capacity]{};
    int pivots[capacity];
    for (int i = 0; i < m; ++i)
    {
        if (fock[i].shape() != out.shape() || error[i].shape() != out.shape() || fock[i].data() == out.data())
            throw std::invalid_argument("Pulay: expected matching matrices and separate output storage");
        for (int j = 0; j <= i; ++j)
        {
            const double value = frobenius_re(error[i], error[j]);
            if (!std::isfinite(value))
                throw std::invalid_argument("Pulay: residual inner products must be finite");
            matrix[i * n + j] = matrix[j * n + i] = value;
        }
        matrix[i * n + m] = matrix[m * n + i] = -1.;
    }
    rhs[m] = -1.;
    if (cxxlapack::gesv<int>(n, 1, matrix, n, pivots, rhs, n) != 0 ||
        !std::all_of(rhs, rhs + m, [](double x) { return std::isfinite(x); }))
    {
        std::ranges::copy(fock.back(), out.begin());
        return;
    }
    out.fill(0.);
    for (int i = 0; i < m; ++i)
    {
        for (std::size_t k = 0; k < out.size(); ++k)
            out.data()[k] += rhs[i] * fock[i].data()[k];
    }
    hermitize(out);
}

RealMatrix sandwich(const RealMatrix& M, const RealMatrix& c2s)
{
    const int nc = static_cast<int>(c2s.shape(0));
    const int ns = static_cast<int>(c2s.shape(1));
    RealMatrix MC = xt::zeros<double>({nc, ns});
    for (int i = 0; i < nc; ++i)
    {
        for (int a = 0; a < ns; ++a)
        {
            double s = 0.0;
            for (int p = 0; p < nc; ++p)
                s += M(i, p) * c2s(p, a);
            MC(i, a) = s;
        }
    }
    RealMatrix out = xt::zeros<double>({ns, ns});
    for (int a = 0; a < ns; ++a)
    {
        for (int b = 0; b < ns; ++b)
        {
            double s = 0.0;
            for (int i = 0; i < nc; ++i)
                s += c2s(i, a) * MC(i, b);
            out(a, b) = s;
        }
    }
    return out;
}

void HermitianDiis::reset(int n)
{
    if (n <= 0)
        throw std::invalid_argument("HermitianDiis: spinor count must be positive");
    count_ = 0;
    const auto size = static_cast<std::size_t>(n);
    for (int i = 0; i < window; ++i)
    {
        fock_[i].resize({size, size});
        error_[i].resize({size, size});
    }
}

void HermitianDiis::advance(const CMat& fock, const CMat& input)
{
    if (fock.size() == 0 || fock.shape() != fock_.front().shape() || input.shape() != fock.shape())
        throw std::invalid_argument("HermitianDiis: incompatible spinor matrix dimensions");
    if (count_ == window)
    {
        std::ranges::rotate(fock_, fock_.begin() + 1);
        std::ranges::rotate(error_, error_.begin() + 1);
    }
    else
    {
        ++count_;
    }
}

void HermitianDiis::next(CMat& fock, const CMat& error)
{
    advance(fock, error);
    std::ranges::copy(error, error_[count_ - 1].begin());
    mix(fock);
}

void HermitianDiis::next(CMat& fock, const CMat& density, const CMat& overlap)
{
    if (overlap.shape() != fock.shape())
        throw std::invalid_argument("HermitianDiis: incompatible spinor matrix dimensions");
    advance(fock, density);
    // Use the incoming history slot as scratch for FP and SP before storing
    // the raw Fock. BLAS sees transposed row-major matrices, so reverse A,B.
    auto& saved = fock_[count_ - 1];
    auto& error = error_[count_ - 1];
    const int n = static_cast<int>(fock.shape(0));
    const auto product = [&](const CMat& a, const CMat& b, CMat& out, const double* alpha, const double* beta) {
        zgemm_("N", "N", &n, &n, &n, alpha, reinterpret_cast<const double*>(b.data()), &n,
               reinterpret_cast<const double*>(a.data()), &n, beta, reinterpret_cast<double*>(out.data()), &n);
    };
    constexpr double minus_one[] = {-1., 0.};
    product(fock, density, saved, one, zero);
    product(saved, overlap, error, one, zero);
    product(overlap, density, saved, one, zero);
    product(saved, fock, error, minus_one, one);
    mix(fock);
}

void HermitianDiis::mix(CMat& fock)
{
    std::ranges::copy(fock, fock_[count_ - 1].begin());
    if (count_ > 1)
        pulay(std::span(fock_).first(count_), std::span(error_).first(count_), fock);
}

Spnucsp int1e_spnucsp(const ShellList& shells, const AtomList& atoms)
{
    for (const native::Shell& sh : shells.shells)
    {
        if (sh.l > kMaxLOrbital)
        {
            throw std::runtime_error("complex_ghf: shell l=" + std::to_string(sh.l) +
                                     " exceeds the pVp orbital limit l=" + std::to_string(kMaxLOrbital));
        }
    }
    const int n = shells.n_basis;
    const int natm = static_cast<int>(atoms.atoms.size());
    std::vector<RealMatrix> M(9);
    for (int c = 0; c < 9; ++c)
        M[static_cast<std::size_t>(c)] = xt::zeros<double>({n, n});
    const auto blocks = blocks_from_shells(shells.shells);
    const int nb = static_cast<int>(blocks.size());
    for (int i = 0; i < nb; ++i)
    {
        for (int j = 0; j < nb; ++j)
        {
            const auto& A = blocks[static_cast<std::size_t>(i)];
            const auto& B = blocks[static_cast<std::size_t>(j)];
            const int nab = A.n_cart * B.n_cart;
            std::vector<double> buf(static_cast<std::size_t>(9 * nab), 0.0);
            spnucsp_block(A, B, atoms.atoms.data(), natm, buf.data());
            for (int comp = 0; comp < 9; ++comp)
            {
                for (int ia = 0; ia < A.n_cart; ++ia)
                {
                    for (int ib = 0; ib < B.n_cart; ++ib)
                    {
                        M[static_cast<std::size_t>(comp)](A.ao_start + ia, B.ao_start + ib) =
                            buf[static_cast<std::size_t>(comp) * nab + static_cast<std::size_t>(ia) * B.n_cart + ib];
                    }
                }
            }
        }
    }
    Spnucsp q;
    // σ·p V σ·p: (yz−zy, zx−xz, xy−yx, xx+yy+zz).
    q.x = M[1 * 3 + 2] - M[2 * 3 + 1];
    q.y = M[2 * 3 + 0] - M[0 * 3 + 2];
    q.z = M[0 * 3 + 1] - M[1 * 3 + 0];
    q.s = M[0] + M[4] + M[8];
    return q;
}

ComplexMatrix block_diag_real(const RealMatrix& a)
{
    const int n = static_cast<int>(a.shape(0));
    CMat B = zeros(2 * n, 2 * n);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            const Cplx v{a(i, j), 0.0};
            B(i, j) = v;
            B(n + i, n + j) = v;
        }
    }
    return B;
}

ComplexMatrix sigma_dot(const RealMatrix& wx, const RealMatrix& wy, const RealMatrix& wz, const RealMatrix& ws)
{
    const int n = static_cast<int>(ws.shape(0));
    if (static_cast<int>(wx.shape(0)) != n || static_cast<int>(wy.shape(0)) != n || static_cast<int>(wz.shape(0)) != n)
        throw std::invalid_argument("sigma_dot: quaternion blocks differ");
    CMat W = zeros(2 * n, 2 * n);
    const Cplx I{0.0, 1.0};
    for (int p = 0; p < n; ++p)
    {
        for (int q = 0; q < n; ++q)
        {
            const Cplx x{wx(p, q), 0.0};
            const Cplx y{wy(p, q), 0.0};
            const Cplx z{wz(p, q), 0.0};
            const Cplx s{ws(p, q), 0.0};
            // i σx, i σy, i σz, I.
            W(p, q) = I * z + s;
            W(p, n + q) = I * x + y;
            W(n + p, q) = I * x - y;
            W(n + p, n + q) = -I * z + s;
        }
    }
    hermitize(W);
    return W;
}

ComplexMatrix x2c1e_get_hcore(const ComplexMatrix& t, const ComplexMatrix& v, const ComplexMatrix& w,
                              const ComplexMatrix& s, double c)
{
    const int nso = static_cast<int>(s.shape(0));
    if (c <= 0.0 || !std::isfinite(c))
        throw std::invalid_argument("x2c1e_get_hcore: speed of light must be finite and positive");
    if (static_cast<int>(t.shape(0)) != nso || static_cast<int>(v.shape(0)) != nso ||
        static_cast<int>(w.shape(0)) != nso)
        throw std::invalid_argument("x2c1e_get_hcore: block shapes differ");
    const int n4 = nso * 2;
    const double inv_4c2 = 0.25 / (c * c);
    const double inv_2c2 = 0.5 / (c * c);
    CMat H = zeros(n4, n4);
    CMat M = zeros(n4, n4);
    for (int i = 0; i < nso; ++i)
    {
        for (int j = 0; j < nso; ++j)
        {
            H(i, j) = v(i, j);
            H(i, nso + j) = t(i, j);
            H(nso + i, j) = t(i, j);
            H(nso + i, nso + j) = w(i, j) * inv_4c2 - t(i, j);
            M(i, j) = s(i, j);
            M(nso + i, nso + j) = t(i, j) * inv_2c2;
        }
    }
    // Full-rank metric: the direct path (eigh of the modified Dirac pair,
    // positive-energy columns).
    const GenEigen dirac = eigh_generalized(H, M, 1e-12);
    if (static_cast<int>(dirac.w.size()) != n4)
        throw std::runtime_error("x2c1e_get_hcore: Dirac spectrum length is not 2 n_so");
    const double split = -c * c;
    if (!(dirac.w[static_cast<std::size_t>(nso - 1)] < split && dirac.w[static_cast<std::size_t>(nso)] > split))
    {
        throw std::runtime_error("x2c1e_get_hcore: Dirac spectrum does not split into n_so "
                                 "negative and n_so positive states about -c^2");
    }
    CMat cl = zeros(nso, nso);
    std::vector<double> epos(static_cast<std::size_t>(nso));
    for (int k = 0; k < nso; ++k)
    {
        epos[static_cast<std::size_t>(k)] = dirac.w[static_cast<std::size_t>(nso) + k];
        for (int i = 0; i < nso; ++i)
            cl(i, k) = dirac.V(i, nso + k);
    }
    // r = (u_kept / sqrt(w)) u_kept† cl† s ; h = r† diag(e) r.
    CMat G = mul(adjoint(cl), mul(s, cl));
    hermitize(G);
    std::vector<double> gw;
    CMat gu;
    linalg::eigh_hermitian(G, gw, gu);
    constexpr double kW = 1e-14;
    std::vector<int> kept;
    kept.reserve(static_cast<std::size_t>(nso));
    for (int k = 0; k < nso; ++k)
    {
        if (gw[static_cast<std::size_t>(k)] > kW)
            kept.push_back(k);
    }
    if (kept.empty())
        throw std::runtime_error("x2c1e_get_hcore: cl† S cl has no eigenvalue above 1e-14");
    const int nk = static_cast<int>(kept.size());
    CMat Uscaled = zeros(nso, nk);
    CMat Udag = zeros(nk, nso);
    for (int col = 0; col < nk; ++col)
    {
        const int k = kept[static_cast<std::size_t>(col)];
        const double inv = 1.0 / std::sqrt(gw[static_cast<std::size_t>(k)]);
        for (int i = 0; i < nso; ++i)
        {
            Uscaled(i, col) = gu(i, k) * inv;
            Udag(col, i) = std::conj(gu(i, k));
        }
    }
    const CMat r = mul(mul(Uscaled, Udag), mul(adjoint(cl), s));
    CMat scaled = zeros(nso, nso);
    for (int i = 0; i < nso; ++i)
    {
        for (int j = 0; j < nso; ++j)
            scaled(i, j) = epos[static_cast<std::size_t>(i)] * r(i, j);
    }
    CMat h1 = mul(adjoint(r), scaled);
    hermitize(h1);
    return h1;
}

struct ComplexGhfCycle
{
    IntegralWorkspace pack;
    SpinorJK jk;
    CMat fock_occupied;
    CMat gradient;
    double residual = 0.;
    CMat h;
    CMat S;
    CMat P;
    CMat F;
    GenEigen orbitals;
    HermitianDiis diis;
    int n_elec = 0;
    double energy = 0.0;
    double previous = 0.0;
    bool have_previous = false;

    ComplexGhfCycle(const Frame& frame, BasisSet basis, int charge, bool x2c)
        : pack(frame, basis, charge, /*compute_eri=*/false, {}, {},
               /*compute_pvp=*/x2c),
          // Budget at most one CDIIS history for reuse across Fock builds.
          // Each pair holds two complex (2n x 2n) matrices for n spatial AOs.
          jk(pack.view(), sizeof(Cplx) * HermitianDiis::window * 2 * 4 * pack.S.size())
    {
        n_elec = pack.n_electrons;
        const int nao = pack.n_basis;
        if (n_elec <= 0 || n_elec > 2 * nao)
        {
            throw std::invalid_argument("complex_ghf: electron count " + std::to_string(n_elec) + " does not fit in " +
                                        std::to_string(2 * nao) + " spinors");
        }
        diis.reset(2 * nao);
        P = zeros(2 * nao, 2 * nao);
        fock_occupied = zeros(2 * nao, n_elec);
        gradient = zeros(2 * nao - n_elec, n_elec);
        if (x2c)
        {
            // GHF.x2c1e → SpinOrbitalX2CHelper.get_hcore / _x2c1e_get_hcore.
            AtomList atoms{frame, charge};
            ShellList shells{atoms, basis};
            Spnucsp q = int1e_spnucsp(shells, atoms);
            if (pack.spherical())
            {
                q.x = sandwich(q.x, pack.c2s);
                q.y = sandwich(q.y, pack.c2s);
                q.z = sandwich(q.z, pack.c2s);
                q.s = sandwich(q.s, pack.c2s);
            }
            const CMat t = block_diag_real(pack.T);
            const CMat v = block_diag_real(pack.V);
            const CMat s = block_diag_real(pack.S);
            const CMat w = sigma_dot(q.x, q.y, q.z, q.s);
            h = x2c1e_get_hcore(t, v, w, s, kLightSpeedAU);
        }
        else
        {
            // GHF.get_hcore: block_diag(T+V, T+V).
            h = block_diag_real(pack.Hcore);
        }
        // GHF.get_ovlp: block_diag(S, S).
        S = block_diag_real(pack.S);
        // init_guess_by_1e: occupy the core Hamiltonian (hf.kernel dm0).
        F = h;
    }
};

void complex_ghf_cycle_delete(ComplexGhfCycle* cycle) { std::default_delete<ComplexGhfCycle>{}(cycle); }

void complex_ghf_cycle_fock(ComplexGhfCycle& c)
{
    c.jk.step(c.P);
    c.F.assign(c.h + c.jk.coulomb() - c.jk.exchange());
    hermitize(c.F);
    c.energy = c.pack.V_nuc + 0.5 * (real_trace_ji(c.h, c.P) + real_trace_ji(c.F, c.P));
    // The mixed Fock diagonalizes a different density. Measure stationarity
    // here, in the orbitals that produced P, before the mix stage.
    if (c.gradient.size() == 0)
    {
        c.residual = 0.;
        return;
    }
    // BLAS sees each row-major matrix transposed. Read the occupied and
    // virtual rows of C^T in place, both with the full spinor stride.
    const int n = static_cast<int>(c.F.shape(0));
    const int occ = c.n_elec;
    const int virt = n - occ;
    auto* fc = reinterpret_cast<double*>(c.fock_occupied.data());
    zgemm_("N", "N", &occ, &n, &n, one, reinterpret_cast<const double*>(c.orbitals.V.data()), &n,
           reinterpret_cast<const double*>(c.F.data()), &n, zero, fc, &occ);
    zgemm_("N", "C", &occ, &virt, &n, one, fc, &occ, reinterpret_cast<const double*>(c.orbitals.V.data() + occ), &n,
           zero, reinterpret_cast<double*>(c.gradient.data()), &occ);
    c.residual = std::sqrt(frobenius_re(c.gradient, c.gradient));
}

double complex_ghf_cycle_residual(const ComplexGhfCycle& c) { return c.residual; }

void complex_ghf_cycle_mix(ComplexGhfCycle& c)
{
    // hf.get_fock with DIIS: extrapolate F on the [F, P] commutator.
    c.diis.next(c.F, c.P, c.S);
}

void complex_ghf_cycle_diagonalize(ComplexGhfCycle& c)
{
    // hf.kernel eig.
    c.orbitals = eigh_generalized(c.F, c.S, 1e-8);
}

void complex_ghf_cycle_density(ComplexGhfCycle& c)
{
    // P^T = (C_occ^T)^H C_occ^T. The lowest eigenvectors occupy the
    // first n_elec columns of the row-major eigenvector matrix.
    const int n = static_cast<int>(c.orbitals.V.shape(0));
    const auto* coeff = reinterpret_cast<const double*>(c.orbitals.V.data());
    zgemm_("C", "N", &n, &n, &c.n_elec, one, coeff, &n, coeff, &n, zero, reinterpret_cast<double*>(c.P.data()), &n);
    hermitize(c.P);
}

ComplexGhfCycleOwner complex_ghf_cycle_open(const Frame& frame, BasisSet basis, int charge, bool x2c)
{
    ComplexGhfCycleOwner own(new ComplexGhfCycle(frame, basis, charge, x2c), &complex_ghf_cycle_delete);
    complex_ghf_cycle_diagonalize(*own);
    complex_ghf_cycle_density(*own);
    return own;
}

double complex_ghf_cycle_energy(const ComplexGhfCycle& c) { return c.energy; }

double complex_ghf_cycle_delta(ComplexGhfCycle& c)
{
    const double delta = c.have_previous ? std::abs(c.energy - c.previous) : std::numeric_limits<double>::infinity();
    c.previous = c.energy;
    c.have_previous = true;
    return delta;
}

} // namespace ATV::cpu::scf::internal
