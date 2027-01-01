#include "gfn1_lattice.h"
#include "atomiverse/core/dispersion/internal/d3_switch.h"
#include <limits>
#include <numbers>

namespace ATV::cpu::semiempirical::internal
{
namespace
{
using namespace basis_data;
using basis::kPi;
using electronic::internal::kShortRangeBohr;
using electronic::internal::kSwitchWidthBohr;

void scatter(std::vector<Triple>& grad, int a, int b, const Triple& r, double slope)
{
    for (int k = 0; k < 3; ++k)
    {
        grad[a][k] += slope * r[k];
        grad[b][k] -= slope * r[k];
    }
}

// The on-site block includes the zero translation exactly once. Nonzero
// images of this atom are off-site hoppings, even for diagonal elements.
template <class F>
void shell_pairs(const Gfn1System& sys, std::span<const double> exponent, int a, const Image& image, F visit)
{
    const int b = image.atom;
    const double r = std::sqrt(image.squared);
    for (int i = sys.atom_sh0[a]; i < sys.atom_sh0[a + 1]; ++i)
    {
        for (int j = sys.atom_sh0[b]; j < sys.atom_sh0[b + 1]; ++j)
        {
            if (electronic::internal::screen_primitive(exponent[i], exponent[j], image.squared))
                continue;
            const auto& si = sys.sh[i];
            const auto& sj = sys.sh[j];
            double scale = 1.;
            double slope = 0.;
            if (r > 0)
            {
                const ShellPolynomial poly(si, sj, r);
                const double h = pair_scale(sys, i, j, basis::hscale_pair);
                scale = h * poly.a * poly.b;
                slope = h * poly.slope / r;
            }
            const ShellOverlap overlap(si, sj, image.squared);
            visit(i, j, overlap, scale, slope);
        }
    }
}

// Factor the CN derivative of normalized Gaussian weights into a
// logarithmic derivative minus its mean over the reference states.
void weights(const gpw::D3MolecularReference& ref, gpw::D3MolecularWorkspace& d3, int a, double cn)
{
    const int z = d3.z[a];
    const int n = ref.reference_count[z];
    auto& w = d3.weight[a];
    auto& dw = d3.derivative[a];
    for (int i = 0; i < n; ++i)
    {
        const double x = ref.reference_cn[z][i] - cn;
        w[i] = -4 * x * x;
        dw[i] = 8 * x;
    }
    const double shift = *std::max_element(w.begin(), w.begin() + n);
    double sum = 0.;
    double mean = 0.;
    for (int i = 0; i < n; ++i)
    {
        w[i] = std::exp(w[i] - shift);
        sum += w[i];
        mean += w[i] * dw[i];
    }
    for (int i = 0; i < n; ++i)
    {
        w[i] /= sum;
        dw[i] = w[i] * (dw[i] - mean / sum);
    }
}
} // namespace

Gfn1Lattice::Gfn1Lattice(const Box& box, const Gfn1System& sys, double angstrom)
    : grid_(box, sys.n_at, angstrom), bohr_(angstrom * units::kAngstromInBohr), exponent_(sys.n_sh),
      dgamma_(sys.gamma.size()), gamma_strain_(sys.gamma.size()), seen_(sys.n_at), sites_(sys.n_at)
{
    for (int i = 0; i < sys.n_sh; ++i)
        exponent_[i] = std::ranges::min_element(sys.sh[i].prim, {}, &basis::Prim::a)->a;
}

double Gfn1Lattice::dispersion(Gfn1System& sys, gpw::D3MolecularWorkspace& d3, std::vector<Triple>& grad)
{
    const auto& ref = gpw::d3_molecular_reference();
    for (int a = 0; a < sys.n_at; ++a)
        weights(ref, d3, a, sys.cn[a]);
    double energy = 0;
    for (int a = 0; a < sys.n_at; ++a)
    {
        const int za = d3.z[a];
        grid_.row(a, Gfn2Lattice::range, [&](const Image& image) {
            const int b = image.atom;
            const int zb = d3.z[b];
            const auto& table = ref.c6[za][zb];
            double c6 = 0.;
            double da = 0.;
            double db = 0.;
            for (int i = 0; i < ref.reference_count[za]; ++i)
            {
                for (int j = 0; j < ref.reference_count[zb]; ++j)
                {
                    const double c = table[7 * i + j];
                    c6 += c * d3.weight[a][i] * d3.weight[b][j];
                    da += c * d3.derivative[a][i] * d3.weight[b][j];
                    db += c * d3.weight[a][i] * d3.derivative[b][j];
                }
            }
            const gpw::D3BJPair pair(3 * ref.r2r4[za] * ref.r2r4[zb], kGfn1D3a1, kGfn1D3a2);
            auto [e, slope] = pair.radial(image.squared, kGfn1D3s6, kGfn1D3s8);
            ATV::dispersion::internal::switch_d3_pair(image.squared, Gfn2Lattice::range, kSwitchWidthBohr, e, slope);
            const double factor = -Gfn2Lattice::weight(a, b);
            energy += factor * c6 * e;
            sys.dEdcn[a] += factor * da * e;
            sys.dEdcn[b] += factor * db * e;
            scatter(grad, a, b, image.r, factor * c6 * slope);
            if (stress_)
                add_dyad(strain_, image.r, image.r, factor * c6 * slope);
        });
    }
    return energy;
}

double Gfn1Lattice::geometry(const LaunchContext& ctx, Gfn1System& sys, gpw::D3MolecularWorkspace& d3,
                             std::vector<Triple>& grad, bool derivatives)
{
    grid_.update(ctx);
    stress_ = ctx.stress_requested;
    strain_.fill(0.);
    const auto x = ctx.frame.span(kAtom_x);
    const auto y = ctx.frame.span(kAtom_y);
    const auto z = ctx.frame.span(kAtom_z);
    std::ranges::fill(grad, Triple{});
    std::ranges::fill(sys.cn, 0.);
    std::ranges::fill(sys.dEdcn, 0.);
    double rep = 0;
    for (int a = 0; a < sys.n_at; ++a)
    {
        sys.xyz[a] = {x[a] * bohr_, y[a] * bohr_, z[a] * bohr_};
        const auto& ea = *sys.el[a];
        grid_.row(a, kShortRangeBohr, [&](const Image& image) {
            const int b = image.atom;
            const auto& eb = *sys.el[b];
            const double r = std::sqrt(image.squared);
            if (!(r > 1.e-12))
                throw std::invalid_argument("GFN1 lattice: coincident atoms");
            const double weight = Gfn2Lattice::weight(a, b);
            const double cn = weight * pair_cn(r, basis::d3_rcov_bohr(ea.z) + basis::d3_rcov_bohr(eb.z), kGfn1D3k1);
            sys.cn[a] += cn;
            sys.cn[b] += cn;
            const double exponent = std::sqrt(ea.alpha * eb.alpha * r) * r;
            const double energy = weight * ea.zeff * eb.zeff * std::exp(-exponent) / r;
            rep += energy;
            const double slope = -energy * (1 + kGfn1RepKExp * exponent) / image.squared;
            scatter(grad, a, b, image.r, slope);
            if (stress_)
                add_dyad(strain_, image.r, image.r, slope);
        });
    }
    for (int i = 0; i < sys.n_sh; ++i)
    {
        auto& sh = sys.sh[i];
        sh.h = sys.el[sh.atom]->level[i - sys.atom_sh0[sh.atom]] - sh.kcn * sys.cn[sh.atom];
    }
    sys.S.fill(0.);
    sys.H0.fill(0.);
    for (int a = 0; a < sys.n_at; ++a)
    {
        const auto add = [&](const Image& image) {
            shell_pairs(sys, exponent_, a, image, [&](int i, int j, const ShellOverlap& overlap, double scale, double) {
                const auto& si = sys.sh[i];
                const auto& sj = sys.sh[j];
                const double h = .5 * (si.h + sj.h) * scale;
                for (int u = 0; u < si.nao; ++u)
                {
                    for (int v = 0; v < sj.nao; ++v)
                    {
                        const double s = overlap.value(u, v, image.r.data());
                        const int mu = si.ao0 + u;
                        const int nu = sj.ao0 + v;
                        sys.S(mu, nu) += s;
                        sys.H0(mu, nu) += s * h;
                        if (a != image.atom)
                        {
                            sys.S(nu, mu) += s;
                            sys.H0(nu, mu) += s * h;
                        }
                    }
                }
            });
        };
        add(Image{a, {}, 0.});
        grid_.row(a, 40., add);
    }
    electrostatics(sys, derivatives);
    return rep + dispersion(sys, d3, grad);
}

namespace
{
double inverse_hardness_squared(const basis::Shell& i, const basis::Shell& j)
{
    const double h = .5 / i.hardness + .5 / j.hardness;
    return h * h;
}

// Split the first two terms of (r^2+h^2)^(-1/2) into Ewald sums.
// What remains decays as r^-5. For r <= 40 Bohr combine the direct
// Gaussian terms with the remainder before subtracting singular powers.
void real_space(Gfn1System& sys, std::span<Triple> derivative, std::span<Strain> strain, int a, int b, const Triple& d,
                double r2, double alpha)
{
    const double r = std::sqrt(r2);
    const double u = alpha == 0 ? 0 : 2 * alpha / std::sqrt(kPi) * std::exp(-alpha * alpha * r2);
    const double long1 = (alpha == 0 ? 1. : std::erf(alpha * r)) / r;
    const double long3 = (long1 - u) / r2;
    const double long5 = (long3 - 2. / 3. * alpha * alpha * u) / r2;
    for (int i = sys.atom_sh0[a]; i < sys.atom_sh0[a + 1]; ++i)
    {
        for (int j = sys.atom_sh0[b]; j < sys.atom_sh0[b + 1]; ++j)
        {
            const double h2 = inverse_hardness_squared(sys.sh[i], sys.sh[j]);
            const double ko = 1. / std::sqrt(r2 + h2);
            const auto ij = static_cast<std::size_t>(i) * sys.n_sh + j;
            sys.gamma[ij] += ko - long1 + .5 * h2 * long3;
            if (!derivative.empty())
            {
                const double slope = long3 - ko * ko * ko - 1.5 * h2 * long5;
                for (int k = 0; k < 3; ++k)
                    derivative[ij][k] += slope * d[k];
                if (!strain.empty())
                    add_dyad(strain[ij], d, d, slope);
            }
        }
    }
}
} // namespace

// Deduplicate periodic images by owner. Each shell block needs exactly
// one reciprocal sum and one contraction of its derivative.
std::span<const int> Gfn1Lattice::sites(int a)
{
    std::fill_n(seen_.begin(), a, 0);
    int count = 0;
    grid_.row(a, std::numeric_limits<double>::infinity(), [&](const Image& image) {
        const int b = image.atom;
        if (b != a && !seen_[b])
        {
            seen_[b] = 1;
            sites_[count++] = b;
        }
    });
    if (count != a)
        throw std::runtime_error("GFN1 lattice: increase NeighborList cutoff to cover every site for Ewald sums");
    return {sites_.data(), static_cast<std::size_t>(count)};
}

void Gfn1Lattice::electrostatics(Gfn1System& sys, bool derivatives)
{
    std::ranges::fill(sys.gamma, 0.);
    auto dg = derivatives ? std::span{dgamma_} : std::span<Triple>{};
    std::ranges::fill(dg, Triple{});
    if (stress_)
        std::ranges::fill(gamma_strain_, Strain{});
    for (int a = 0; a < sys.n_at; ++a)
    {
        ewald_block(sys, a, a, dg);
        for (int b : sites(a))
            ewald_block(sys, a, b, dg);
    }
}

// The registered list supplies each distinct site. Its wrapped displacement
// spans less than one cell along each fractional axis, so the translation
// grid covers the full 40 Bohr sphere and the outer corners. Use one
// distance per image to choose the direct or tail formula, since a ghost
// coordinate can round to the other side of the split.
void Gfn1Lattice::ewald_block(Gfn1System& sys, int a, int b, std::span<Triple> dg)
{
    const bool derivatives = !dg.empty();
    auto ds = stress_ ? std::span{gamma_strain_} : std::span<Strain>{};
    const double alpha = grid_.alpha();
    const double volume = grid_.volume();
    const double zero1 = -kPi / (volume * alpha * alpha);
    // Finite part of the inverse-cube sum after removing its zero-mode pole.
    const double zero3 = 2 * kPi * (2 * std::log(2 * alpha) + std::numbers::egamma - 2) / volume;
    Triple delta{};
    for (int k = 0; k < 3; ++k)
        delta[k] = sys.xyz[a][k] - sys.xyz[b][k];
    for (const auto& offset : grid_.charge_translations())
    {
        Triple d{};
        double r2 = 0.;
        for (int k = 0; k < 3; ++k)
        {
            d[k] = delta[k] + offset[k];
            r2 += d[k] * d[k];
        }
        if (a == b && r2 == 0.)
            continue; // The on-site hardness and self correction are added below.
        real_space(sys, dg, ds, a, b, d, r2, r2 <= 1600. ? alpha : 0.);
    }
    const double self = a == b ? 2 * alpha / std::sqrt(kPi) : 0.;
    double sum1 = zero1 - self;
    double sum3 = zero3 - 2. / 3. * alpha * alpha * self;
    Triple d1{};
    Triple d3{};
    Strain strain1{};
    Strain strain3{};
    for (const auto& wave : grid_.waves())
    {
        const auto& g = wave.g;
        const double phase = g[0] * delta[0] + g[1] * delta[1] + g[2] * delta[2];
        const double c = std::cos(phase);
        sum1 += wave.w * c;
        sum3 += wave.w3 * c;
        // At fixed fractional coordinates the phase is invariant. Only
        // the reciprocal vector length and the inverse volume change.
        if (stress_)
        {
            add_dyad(strain1, g, g, wave.slope * c);
            add_dyad(strain3, g, g, wave.w * c);
        }
        if (derivatives)
        {
            const double s = std::sin(phase);
            for (int k = 0; k < 3; ++k)
            {
                d1[k] -= wave.w * s * g[k];
                d3[k] -= wave.w3 * s * g[k];
            }
        }
    }
    // The zero modes scale with inverse volume. The self corrections do not.
    for (int k = 0; k < 3; ++k)
    {
        strain1[k] -= sum1 + self;
        strain3[k] -= sum3 + 2. / 3. * alpha * alpha * self;
    }
    for (int i = sys.atom_sh0[a]; i < sys.atom_sh0[a + 1]; ++i)
    {
        for (int j = sys.atom_sh0[b]; j < sys.atom_sh0[b + 1]; ++j)
        {
            const double h2 = inverse_hardness_squared(sys.sh[i], sys.sh[j]);
            const auto ij = static_cast<std::size_t>(i) * sys.n_sh + j;
            sys.gamma[ij] += sum1 - .5 * h2 * sum3 + (a == b ? 1 / std::sqrt(h2) : 0.);
            if (a != b)
                sys.gamma[static_cast<std::size_t>(j) * sys.n_sh + i] = sys.gamma[ij];
            if (derivatives)
            {
                for (int k = 0; k < 3; ++k)
                    dg[ij][k] += d1[k] - .5 * h2 * d3[k];
            }
            if (stress_)
            {
                for (std::size_t k = 0; k < strain_.size(); ++k)
                    ds[ij][k] += strain1[k] - .5 * h2 * strain3[k];
            }
        }
    }
}

// Contract the Ewald derivatives only after the shell charges have converged.
// The self block contributes to strain even though its net force vanishes.
void Gfn1Lattice::charge_gradient(const Gfn1System& sys, std::span<const double> q, std::vector<Triple>& grad)
{
    for (int a = 0; a < sys.n_at; ++a)
    {
        const auto contract = [&](int b) {
            const double weight = Gfn2Lattice::weight(a, b);
            for (int i = sys.atom_sh0[a]; i < sys.atom_sh0[a + 1]; ++i)
            {
                for (int j = sys.atom_sh0[b]; j < sys.atom_sh0[b + 1]; ++j)
                {
                    const auto ij = static_cast<std::size_t>(i) * sys.n_sh + j;
                    const double qq = q[i] * q[j];
                    if (a != b)
                        scatter(grad, a, b, dgamma_[ij], qq);
                    if (stress_)
                    {
                        for (std::size_t k = 0; k < strain_.size(); ++k)
                            strain_[k] += weight * qq * gamma_strain_[ij][k];
                    }
                }
            }
        };
        if (stress_)
            contract(a);
        for (int b : sites(a))
            contract(b);
    }
}

void Gfn1Lattice::gradient(Gfn1System& sys, const linalg::RealMatrix& p, const linalg::RealMatrix& w,
                           std::span<const double> v, std::span<const double> q, std::vector<Triple>& grad)
{
    charge_gradient(sys, q, grad);
    for (int a = 0; a < sys.n_at; ++a)
    {
        const auto add = [&](const Image& image) {
            const int b = image.atom;
            const double weight = Gfn2Lattice::weight(a, b);
            shell_pairs(sys, exponent_, a, image,
                        [&](int i, int j, const ShellOverlap& overlap, double scale, double slope) {
                            const auto& si = sys.sh[i];
                            const auto& sj = sys.sh[j];
                            const double h = .5 * (si.h + sj.h);
                            const double shift = .5 * (v[i] + v[j]);
                            double chain = 0.;
                            for (int u = 0; u < si.nao; ++u)
                            {
                                for (int t = 0; t < sj.nao; ++t)
                                {
                                    Triple ds{};
                                    const double s = overlap.value(u, t, image.r.data(), ds.data());
                                    const int mu = si.ao0 + u;
                                    const int nu = sj.ao0 + t;
                                    const double density = p(mu, nu);
                                    chain += density * s;
                                    const double factor = 2 * (density * (h * scale + shift) - w(mu, nu));
                                    if (a != b)
                                        scatter(grad, a, b, ds, factor);
                                    if (stress_)
                                        add_dyad(strain_, ds, image.r, weight * factor);
                                }
                            }
                            if (a != b)
                                scatter(grad, a, b, image.r, 2 * chain * h * slope);
                            if (stress_)
                                add_dyad(strain_, image.r, image.r, 2 * weight * chain * h * slope);
                            sys.dEdcn[a] -= weight * chain * scale * si.kcn;
                            sys.dEdcn[b] -= weight * chain * scale * sj.kcn;
                        });
        };
        add(Image{a, {}, 0.});
        grid_.row(a, 40., add);
    }
    for (int a = 0; a < sys.n_at; ++a)
    {
        grid_.row(a, kShortRangeBohr, [&](const Image& image) {
            const int b = image.atom;
            const double r = std::sqrt(image.squared);
            const double rc = basis::d3_rcov_bohr(sys.el[a]->z) + basis::d3_rcov_bohr(sys.el[b]->z);
            const double f = pair_cn(r, rc, kGfn1D3k1);
            const double slope = -(sys.dEdcn[a] + sys.dEdcn[b]) * f * (1 - f) * kGfn1D3k1 * rc / (image.squared * r);
            if (a != b)
                scatter(grad, a, b, image.r, slope);
            if (stress_)
                add_dyad(strain_, image.r, image.r, Gfn2Lattice::weight(a, b) * slope);
        });
    }
}
} // namespace ATV::cpu::semiempirical::internal
