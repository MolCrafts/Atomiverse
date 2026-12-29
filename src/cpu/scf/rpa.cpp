/// @file cpu/scf/rpa.cpp
/// @brief Closed-shell direct RPA (dRPA) correlation energy — Furche plasmon
///        formula on the Coulomb-only Casida spectrum (α_hf = 0).

#include "atomiverse/cpu/scf/rpa.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV::cpu::scf
{

template <typename Method>
DirectRPA<Method>::DirectRPA(const Method& mf) : mf_(&mf)
{
}

template <typename Method>
DirectRPAResult DirectRPA<Method>::run() const
{
    const Method& mf = *mf_;
    if (!mf.has_result())
        throw std::runtime_error("DirectRPA::run: no SCF result — call calc_energy(frame) first");

    const SlaterDeterminant& det = mf.determinant();
    if (!det.restricted() || det.generalized())
    {
        throw std::runtime_error("DirectRPA::run: closed-shell RHF reference required "
                                 "(no fallback)");
    }

    using Spin = SlaterDeterminant::Spin;
    const RealMatrix& C = det.coefficients(Spin::alpha);
    const RealVector& eps_raw = det.orbital_energies(Spin::alpha);
    const auto& occupations = det.occupations(Spin::alpha);
    const int n_mo = static_cast<int>(C.shape()[1]);
    if (n_mo != static_cast<int>(eps_raw.size()))
        throw std::runtime_error("DirectRPA::run: MO dimension mismatch");

    std::vector<int> occ;
    std::vector<int> virt;
    for (int p = 0; p < n_mo; ++p)
    {
        const double f = occupations(p);
        if (f == 1.0)
        {
            occ.push_back(p);
        }
        else if (f == 0.0)
        {
            virt.push_back(p);
        }
        else
        {
            throw std::invalid_argument("DirectRPA::run: fractional occupation — integer "
                                        "occupations only");
        }
    }
    if (occ.empty() || virt.empty())
    {
        throw std::invalid_argument("DirectRPA::run: need at least one occupied and one virtual "
                                    "orbital (no fallback)");
    }

    // Transform the smaller block first on both AO pairs. (ai|bj) = (ia|jb),
    // so the same permutation of gaps and K preserves the spectrum.
    const bool occ_first = occ.size() <= virt.size();
    const auto& first = occ_first ? occ : virt;
    const auto& second = occ_first ? virt : occ;
    xt::xtensor<double, 2> ordered(C.shape());
    std::size_t col = 0;
    for (const auto* block : {&first, &second})
    {
        for (int p : *block)
        {
            for (std::size_t mu = 0; mu < C.shape()[0]; ++mu)
                ordered(mu, col) = C(mu, p);
            ++col;
        }
    }

    const auto n = first.size() * second.size();
    std::vector<double> gap(n);
    std::vector<double> root_gap(n);
    for (std::size_t p = 0; p < n; ++p)
    {
        const int a = first[p / second.size()];
        const int b = second[p % second.size()];
        gap[p] = occ_first ? eps_raw(b) - eps_raw(a) : eps_raw(a) - eps_raw(b);
        if (!std::isfinite(gap[p]) || gap[p] <= internal::kAmBFloor)
            throw std::runtime_error("DirectRPA::run: invalid orbital gap");
        root_gap[p] = std::sqrt(gap[p]);
    }

    const auto pack = mf.integral_view_();
    const int split = static_cast<int>(first.size());
    auto K = [&] {
        if (pack.ERI.size())
            return ao2mo_ovov(pack.ERI, ordered, split, n_mo);
        // The RHF cache screens at SCF precision. Rebuild packed pairs
        // below roundoff for the spectrum, replacing the larger dense ERI.
        internal::ExactJK pairs;
        constexpr double eps = std::numeric_limits<double>::epsilon();
        pairs.prepare(pack, std::numeric_limits<double>::max(), false, 0.0, eps * eps);
        const xt::xtensor<double, 2> co = xt::view(ordered, xt::all(), xt::range(0, split));
        const xt::xtensor<double, 2> cv = xt::view(ordered, xt::all(), xt::range(split, n_mo));
        return ao2mo_cached_ov(pairs, co, cv, co, cv);
    }();
    // A-B = D is diagonal. Replace the lower triangle of K in place by
    // sqrt(D) (D + 4K) sqrt(D). No exchange block or amplitudes are needed.
    long double trace = 0;
    for (std::size_t p = 0; p < n; ++p)
    {
        double* row = K.data() + p * n;
        trace += gap[p] + 2 * row[p];
        for (std::size_t q = 0; q <= p; ++q)
        {
            row[q] = root_gap[p] * (4 * row[q] + (p == q ? gap[p] : 0)) * root_gap[q];
            if (!std::isfinite(row[q]))
                throw std::runtime_error("DirectRPA::run: nonfinite response");
        }
    }
    const auto squared = xt::linalg::eigvalsh(xt::reshape_view(K, {n, n}), 'L');
    DirectRPAResult out;
    out.tr_A = static_cast<double>(trace);
    out.omega_ha.resize(n);
    long double sum = 0;
    for (std::size_t p = 0; p < n; ++p)
    {
        if (!std::isfinite(squared(p)) || squared(p) <= internal::kOmega2Tol)
            throw std::runtime_error("DirectRPA::run: invalid squared excitation energy");
        out.omega_ha[p] = std::sqrt(squared(p));
        sum += out.omega_ha[p];
    }
    out.e_corr = 0.5 * (static_cast<double>(sum) - out.tr_A);
    out.e_tot = mf.energy() + out.e_corr;
    return out;
}

template class DirectRPA<RHF>;

} // namespace ATV::cpu::scf
