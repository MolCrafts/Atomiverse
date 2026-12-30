/// @file src/cpu/electronic/smearing.cpp
/// @brief Metallic occupation smearing implementations.
#include "atomiverse/electronic/smearing.h"
#include "atomiverse/electronic/internal/smearing_derivative.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::electronic
{

namespace
{

constexpr AccReal kSqrtPi = static_cast<AccReal>(1.77245385090551602729);

// Fermi–Dirac cutoffs: the occupation is at its limits beyond |x| = 200, and
// the entropy term is zero beyond |x| = 36.
constexpr AccReal kFermiDiracOccupationCutoff = static_cast<AccReal>(200);
constexpr AccReal kFermiDiracEntropyCutoff = static_cast<AccReal>(36);
// Bisection stops at |N(mu) - N| < 1e-10 within 300 steps.
constexpr AccReal kFermiCountTolerance = static_cast<AccReal>(1e-10);
constexpr int kFermiBisectionSteps = 300;
// Signed MP1 counts can need more damped Newton steps than a nonnegative
// filling; the cap matches the bisection budget.
constexpr int kFermiNewtonSteps = 300;

// Gaussian-weighted, coefficient-normalized Hermite recurrence. Keeping
// A_n H_m exp(-x^2) together avoids factorial/polynomial overflow. At |x|>40
// every relevant double-precision tail is zero; never cap the exponential
// at exp(-200) and then multiply a polynomial that grows without bound.
struct MPTerms
{
    AccReal correction = 0;
    AccReal even_last = 0;
    AccReal delta = 0;
    AccReal delta_odd = 0;
};

MPTerms mp_terms(AccReal x, int order)
{
    MPTerms out;
    if (std::abs(x) > static_cast<AccReal>(40))
        return out;
    AccReal even = std::exp(-x * x) / kSqrtPi;
    AccReal odd = 0;
    out.delta = even;
    out.delta_odd = static_cast<AccReal>(2) * x * even;
    for (int n = 1; n <= order; ++n)
    {
        // odd = A_n H_(2n-1) exp; even = A_n H_(2n) exp.
        const auto dn = static_cast<AccReal>(n);
        odd = -x * even / (static_cast<AccReal>(2) * dn) + (dn - static_cast<AccReal>(1)) / dn * odd;
        even = static_cast<AccReal>(2) * x * odd + (static_cast<AccReal>(1) - static_cast<AccReal>(0.5) / dn) * even;
        out.correction += odd;
        out.delta += even;
        out.delta_odd += static_cast<AccReal>(2) * x * even - static_cast<AccReal>(4) * dn * odd;
    }
    out.even_last = even;
    return out;
}

AccReal fd_entropy(AccReal f)
{
    // Exact endpoint limits, including f rounded to one. 1-1e-30 == 1
    // in double, so an epsilon clamp does not protect 0*log(0).
    if (f <= static_cast<AccReal>(0) || f >= static_cast<AccReal>(1))
        return static_cast<AccReal>(0);
    return -(f * std::log(f) + (static_cast<AccReal>(1) - f) * std::log1p(-f));
}

} // namespace

AccReal internal::gaussian_band_derivative(AccReal x, AccReal width, int order)
{
    return 2 * mp_terms(x, order).delta / width;
}

AccReal smear_f_spinless(AccReal x, Smearing kind, int mp_order)
{
    switch (kind)
    {
    case Smearing::none:
        throw std::invalid_argument("smear_f_spinless: Smearing::none is fixed filling, not a law");
    case Smearing::fermi_dirac: {
        // f = 1 / (1 + exp(x)); stable limits
        if (x > kFermiDiracOccupationCutoff)
            return static_cast<AccReal>(0);
        if (x < -kFermiDiracOccupationCutoff)
            return static_cast<AccReal>(1);
        return static_cast<AccReal>(1) / (static_cast<AccReal>(1) + std::exp(x));
    }
    case Smearing::gaussian: {
        return static_cast<AccReal>(0.5) * std::erfc(static_cast<double>(x));
    }
    case Smearing::methfessel_paxton: {
        if (mp_order < 1)
        {
            throw std::invalid_argument("smear_f_spinless: mp_order must be >= "
                                        "1 for Methfessel-Paxton");
        }
        // MP occupations are quasi-occupations: their signed tails may
        // lie outside [0,1]. Clamping destroys s'(x)=x f'(x).
        return static_cast<AccReal>(0.5) * std::erfc(static_cast<double>(x)) + mp_terms(x, mp_order).correction;
    }
    }
    throw std::invalid_argument("smear_f_spinless: unknown kind");
}

AccReal smear_f_band(AccReal eig, AccReal mu, AccReal degauss, Smearing kind, int mp_order)
{
    if (!(degauss > static_cast<AccReal>(0)))
        throw std::invalid_argument("smear_f_band: degauss must be > 0");
    const AccReal x = (eig - mu) / degauss;
    return static_cast<AccReal>(2) * smear_f_spinless(x, kind, mp_order);
}

AccReal smear_f_spinor(AccReal eig, AccReal mu, AccReal degauss, Smearing kind, int mp_order)
{
    if (!(degauss > static_cast<AccReal>(0)))
        throw std::invalid_argument("smear_f_spinor: degauss must be > 0");
    const AccReal x = (eig - mu) / degauss;
    return smear_f_spinless(x, kind, mp_order);
}

AccReal smear_entropy_band(AccReal eig, AccReal mu, AccReal degauss, Smearing kind, int mp_order)
{
    if (!(degauss > static_cast<AccReal>(0)))
        throw std::invalid_argument("smear_entropy_band: degauss must be > 0");
    const AccReal x = (eig - mu) / degauss;
    switch (kind)
    {
    case Smearing::none:
        throw std::invalid_argument("smear_entropy_band: Smearing::none is fixed filling, not a law");
    case Smearing::fermi_dirac: {
        if (std::abs(x) > kFermiDiracEntropyCutoff)
            return static_cast<AccReal>(0);
        return static_cast<AccReal>(2) * fd_entropy(smear_f_spinless(x, kind, mp_order));
    }
    case Smearing::gaussian: {
        return std::abs(x) > static_cast<AccReal>(40) ? static_cast<AccReal>(0) : std::exp(-x * x) / kSqrtPi;
    }
    case Smearing::methfessel_paxton: {
        if (mp_order < 1)
            throw std::invalid_argument("smear_entropy_band: mp_order must be >= 1");
        // s_spinless=.5*A_N*H_(2N)*exp(-x^2); band degeneracy is two. It
        // satisfies s'=x f'.
        return mp_terms(x, mp_order).even_last;
    }
    }
    throw std::invalid_argument("smear_entropy_band: unknown kind");
}

AccReal smear_entropy_spinor(AccReal eig, AccReal mu, AccReal degauss, Smearing kind, int mp_order)
{
    // Half the closed-shell band entropy (one spin channel).
    return static_cast<AccReal>(0.5) * smear_entropy_band(eig, mu, degauss, kind, mp_order);
}

namespace
{

AccReal nelec_of_mu(const std::vector<AccReal>& evals, const std::vector<AccReal>& weights, AccReal mu, AccReal degauss,
                    Smearing kind, int mp_order, AccReal spin_degen)
{
    AccReal n = 0;
    const std::size_t m = evals.size();
    for (std::size_t i = 0; i < m; ++i)
        n += weights[i] * spin_degen * smear_f_spinless((evals[i] - mu) / degauss, kind, mp_order);
    return n;
}

} // namespace

namespace
{
void validate_filling(const std::vector<AccReal>& evals, const std::vector<AccReal>& weights, AccReal n_elec,
                      AccReal degauss, Smearing kind, int mp_order, AccReal spin_degen)
{
    if (evals.empty())
        throw std::invalid_argument("find_fermi_level: empty spectrum");
    if (evals.size() != weights.size())
        throw std::invalid_argument("find_fermi_level: evals/weights size mismatch");
    if (!(degauss > static_cast<AccReal>(0)))
        throw std::invalid_argument("find_fermi_level: degauss must be > 0");
    if (!(n_elec > static_cast<AccReal>(0)))
        throw std::invalid_argument("find_fermi_level: n_elec must be > 0");
    if (!(spin_degen > static_cast<AccReal>(0)))
        throw std::invalid_argument("find_fermi_level: spin_degen must be > 0");

    AccReal capacity = 0;
    for (std::size_t i = 0; i < evals.size(); ++i)
    {
        if (!std::isfinite(evals[i]) || !std::isfinite(weights[i]) || weights[i] < static_cast<AccReal>(0))
        {
            throw std::invalid_argument("find_fermi_level: spectrum/weights must be finite and weights "
                                        "nonnegative");
        }
        capacity += weights[i] * spin_degen;
    }
    if (n_elec > capacity)
        throw std::invalid_argument("find_fermi_level: electron count exceeds weighted band capacity");
    if (kind == Smearing::methfessel_paxton && mp_order < 1)
        throw std::invalid_argument("find_fermi_level: mp_order must be >= 1");
}
} // namespace

AccReal find_fermi_level(const std::vector<AccReal>& evals, const std::vector<AccReal>& weights, AccReal n_elec,
                         AccReal degauss, Smearing kind, int mp_order, AccReal spin_degen)
{
    validate_filling(evals, weights, n_elec, degauss, kind, mp_order, spin_degen);
    const auto [emin, emax] = std::ranges::minmax(evals);

    constexpr AccReal count_tol = kFermiCountTolerance;
    AccReal lo = emin - static_cast<AccReal>(10) * degauss;
    AccReal hi = emax + static_cast<AccReal>(10) * degauss;
    const auto count = [&](AccReal mu, Smearing mode) {
        return nelec_of_mu(evals, weights, mu, degauss, mode, mp_order, spin_degen);
    };
    const auto bisect = [&](Smearing mode) {
        AccReal lower = lo;
        AccReal upper = hi;
        for (int expand = 0; expand < 20 && (count(lower, mode) > n_elec || count(upper, mode) < n_elec); ++expand)
        {
            lower -= static_cast<AccReal>(20) * degauss;
            upper += static_cast<AccReal>(20) * degauss;
        }
        if (count(lower, mode) > n_elec || count(upper, mode) < n_elec)
            throw std::runtime_error("find_fermi_level: cannot bracket electron count");
        for (int it = 0; it < kFermiBisectionSteps; ++it)
        {
            const AccReal mid = static_cast<AccReal>(0.5) * lower + static_cast<AccReal>(0.5) * upper;
            const AccReal residual = count(mid, mode) - n_elec;
            // Stop on N, including an exactly filled gap plateau. Shrinking
            // only the energy bracket drives mu to a gap edge and creates
            // artificial entropy even when N was already correct.
            if (std::abs(residual) <= count_tol)
                return mid;
            if (mid == lower || mid == upper)
                break;
            if (residual < static_cast<AccReal>(0))
            {
                lower = mid;
            }
            else
            {
                upper = mid;
            }
        }
        throw std::runtime_error("find_fermi_level: electron count did not converge");
    };
    if (kind != Smearing::methfessel_paxton)
        return bisect(kind);

    // MP N(mu) need not be monotone. First obtain a Gaussian root, accept an
    // already-correct plateau, then minimize [N(mu)-Ntarget]^2.
    AccReal mu = bisect(Smearing::gaussian);
    AccReal residual = count(mu, kind) - n_elec;
    for (int it = 0; it < kFermiNewtonSteps; ++it)
    {
        if (std::abs(residual) <= count_tol)
            return mu;
        AccReal first = 0;
        AccReal second = 0;
        for (std::size_t i = 0; i < evals.size(); ++i)
        {
            const auto terms = mp_terms((evals[i] - mu) / degauss, mp_order);
            const AccReal factor = weights[i] * spin_degen;
            first += factor * terms.delta / degauss;
            second += factor * terms.delta_odd / (degauss * degauss);
        }
        const AccReal denominator = std::abs(first * first + residual * second);
        if (!(denominator > static_cast<AccReal>(0)) || !std::isfinite(denominator))
            break;
        AccReal step = residual * first / denominator;
        bool accepted = false;
        for (int backtrack = 0; backtrack < 30; ++backtrack)
        {
            const AccReal trial = mu - step;
            if (std::isfinite(trial) && trial >= lo && trial <= hi)
            {
                const AccReal r = count(trial, kind) - n_elec;
                if (std::abs(r) < std::abs(residual))
                {
                    mu = trial;
                    residual = r;
                    accepted = true;
                    break;
                }
            }
            step *= static_cast<AccReal>(0.5);
        }
        if (!accepted)
            break;
    }
    // Sign-bracket bisection still guarantees a root of continuous MP N(mu)
    // when minimization fails; never return a spectrum midpoint with bad N.
    return bisect(kind);
}

SmearFill fill_occupations(const std::vector<AccReal>& evals, const std::vector<AccReal>& weights, AccReal mu,
                           AccReal degauss, Smearing kind, int mp_order, AccReal spin_degen)
{
    if (evals.size() != weights.size())
        throw std::invalid_argument("fill_occupations: evals/weights size mismatch");
    if (!(degauss > static_cast<AccReal>(0)) || !(spin_degen > static_cast<AccReal>(0)))
        throw std::invalid_argument("fill_occupations: width and spin degeneracy must be positive");
    SmearFill out;
    out.occ.resize(evals.size());
    for (std::size_t i = 0; i < evals.size(); ++i)
    {
        out.occ[i] = spin_degen * smear_f_spinless((evals[i] - mu) / degauss, kind, mp_order);
        out.n_occ += weights[i] * out.occ[i];
        out.entropy += weights[i] * spin_degen * smear_entropy_spinor(evals[i], mu, degauss, kind, mp_order);
    }
    return out;
}

} // namespace ATV::electronic
