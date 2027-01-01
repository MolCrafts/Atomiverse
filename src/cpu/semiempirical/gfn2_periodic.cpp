/// @file src/cpu/semiempirical/gfn2_periodic.cpp
/// @brief GFN2-xTB periodic geometry and Ewald sums for energy and strain.
#include "gfn2_common.h"
#include "gfn2_evaluation.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::semiempirical
{
using basis_data::kGfn2AesDmp3;
using basis_data::kGfn2AesDmp5;
using basis_data::kGfn2Kexp;
using basis_data::kGfn2KexpLight;
using internal::basis::kPi;
using internal::gfn2::cn_count;
using internal::gfn2::damp;
using internal::gfn2::dot3;
using internal::gfn2::kBohr;
using internal::gfn2::rthr;
using internal::gfn2::thv;

// The finite r^-5 charge tail uses a single cell of representatives.
// Only a cluster spanning less than half a period in all three directions
// has a unique contiguous image up to translation. For a crystal, including
// a layer or chain, keep the primary-cell origin on every axis. Moving just
// one projection changes which terms enter the finite three-dimensional sum.
// Only the Ewald coordinates change. The full list owns the real-space images.
void GFN2::Evaluation::lattice_positions(const Frame& frame)
{
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const auto& box = frame.box;
    const auto origin = box.to_fractional({x[0], y[0], z[0]});
    Vec3 lower = Vec3::zeros();
    Vec3 upper = Vec3::zeros();
    for (std::size_t a = 0; a < nat; ++a)
    {
        const auto s = box.to_fractional({x[a], y[a], z[a]});
        for (int d = 0; d < 3; ++d)
        {
            xyz[a][d] = s[d];
            const double offset = std::remainder(s[d] - origin[d], 1.);
            lower[d] = std::min(lower[d], offset);
            upper[d] = std::max(upper[d], offset);
        }
    }
    // A point on a skew face can wrap to 1 - roundoff instead of 0.
    constexpr double roundoff = 16 * std::numeric_limits<double>::epsilon();
    const Vec3 extent = upper - lower;
    const bool compact = std::max({extent[0], extent[1], extent[2]}) < 0.5 - roundoff;
    for (auto& r : xyz)
    {
        for (int d = 0; d < 3; ++d)
        {
            if (compact)
            {
                r[d] = std::remainder(r[d] - origin[d], 1.);
            }
            else
            {
                r[d] -= std::floor(r[d] + roundoff);
            }
        }
        const auto point = box.to_cartesian({r[0], r[1], r[2]}) * (angstrom * kBohr);
        r = {point[0], point[1], point[2]};
    }
}

void GFN2::Evaluation::periodic_geometry()
{
    dispersion->reset(Z);
    rep = 0;
    strain.fill(0.);
    cn.assign(nat, 0.);
    for (int i = 0; i < n_at; ++i)
    {
        lattice->row(i, 50., [&](const internal::Image& image) {
            if (image.squared < 1.e-20)
            {
                throw std::invalid_argument("GFN2 lattice: coincident atoms");
            }
            dispersion->count(i, image);
            if (image.squared > 900.)
            {
                return;
            }
            const int j = image.atom;
            const auto& a = *el[i];
            const auto& b = *el[j];
            const double r = std::sqrt(image.squared);
            const double weight = internal::Gfn2Lattice::weight(i, j);
            const double c = weight * cn_count(r, (a.rcov + b.rcov) * kBohr);
            cn[i] += c;
            cn[j] += c;
            const double power = (a.z > 2 || b.z > 2) ? kGfn2Kexp : kGfn2KexpLight;
            rep += weight * a.zeff * b.zeff * std::exp(-std::sqrt(a.alpha_rep * b.alpha_rep) * std::pow(r, power)) / r;
        });
    }
    dispersion->prepare();
    for (int i = 0; i < n_at; ++i)
    {
        dispersion->accumulate(i, lattice->dispersion_row(i));
    }
}

namespace
{
constexpr int first_axis[] = {0, 0, 1, 0, 1, 2};
constexpr int second_axis[] = {0, 1, 1, 2, 2, 2};

// Contraction with a symmetric tensor T. Since the quadrupoles are traceless,
// their interaction with the dipole-dipole kernel is -Q:T/3.
struct Projection
{
    Grad3 vector{};
    std::array<double, 6> tensor{};
    double trace = 0;
    Projection(double qa, double qb, const Grad3& ma, const Grad3& mb, const std::array<double, 6>& ta,
               const std::array<double, 6>& tb)
    {
        for (int d = 0; d < 3; ++d)
            vector[d] = qa * mb[d] - qb * ma[d];
        for (int k = 0; k < 6; ++k)
        {
            const int i = first_axis[k];
            const int j = second_axis[k];
            tensor[k] = 0.5 * (ma[i] * mb[j] + ma[j] * mb[i]) - (qa * tb[k] + qb * ta[k]) / 3.;
        }
        trace = dot3(ma.data(), mb.data());
    }
};
} // namespace

double GFN2::Evaluation::periodic_aes(const Moments& q)
{
    double energy = 0;
    for (int a = 0; a < n_at; ++a)
    {
        for (int b = 0; b <= a; ++b)
        {
            const auto& p = tensors[a * nat + b];
            const double scale = internal::Gfn2Lattice::weight(a, b);
            const auto& ma = q.mu[a];
            const auto& mb = q.mu[b];
            double va = dot3(mb.data(), p.field.data());
            double vb = -dot3(ma.data(), p.field.data());
            for (int k = 0; k < 6; ++k)
            {
                const double value = -p.hessian[k] * (first_axis[k] == second_axis[k] ? 1. : 2.) / 3.;
                va += value * q.th[b][k];
                vb += value * q.th[a][k];
                vth[a][k] += scale * q.q[b] * value;
                vth[b][k] += scale * q.q[a] * value;
            }
            vq[a] += scale * va;
            vq[b] += scale * vb;
            Grad3 da{};
            Grad3 db{};
            thv(p.hessian, mb.data(), da.data());
            thv(p.hessian, ma.data(), db.data());
            for (int k = 0; k < 3; ++k)
            {
                vmu[a][k] += scale * (da[k] - q.q[b] * p.field[k]);
                vmu[b][k] += scale * (db[k] + q.q[a] * p.field[k]);
            }
            energy += scale * (q.q[a] * va + q.q[b] * vb + dot3(ma.data(), da.data()));
        }
    }
    return energy;
}

// Outside 40 Bohr the erfc part is below 2e-12. Complete the two
// algebraic tails on the Ewald translation grids, separately from the
// neighbor sum. The 1/r^5 remainder uses one common cell of representatives.
// The multipole remainder uses a normalized partition over the closest
// images. All origins have the same inner sphere, whose weight is one.
template <bool derivative>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the value and derivative use the same two Ewald grids
void GFN2::Evaluation::far_field(int a, int b, const Grad3& delta)
{
    const double weight = internal::Gfn2Lattice::weight(a, b);
    const auto plus = [](const Grad3& v, const Grad3& t) { return Grad3{v[0] + t[0], v[1] + t[1], v[2] + t[2]}; };
    for (const auto& t : lattice->charge_translations())
    {
        const auto r = plus(delta, t);
        const double r2 = dot3(r.data(), r.data());
        if (r2 <= 1600.)
        {
            continue;
        }
        const double inv = 1 / std::sqrt(r2);
        const double inv3 = inv / r2;
        double dr = 0;
        for (int i = sh0[a]; i < sh0[a + 1]; ++i)
        {
            for (int j = sh0[b]; j < sh0[b + 1]; ++j)
            {
                const double h = 2 / (hardness[i] + hardness[j]);
                const double ko = 1 / std::sqrt(r2 + h * h);
                if constexpr (derivative)
                {
                    dr += dn[i] * dn[j] * (inv3 - ko * ko * ko - 1.5 * h * h * inv3 / r2);
                }
                else
                {
                    gamma[U(i) * n_sh + j] += ko - inv + 0.5 * h * h * inv3;
                }
            }
        }
        if constexpr (derivative)
        {
            scatter(a, b, r, r, weight * dr);
        }
    }
    Grad3 nearest{};
    double best = std::numeric_limits<double>::infinity();
    for (const auto& t : lattice->origins())
    {
        const auto r = plus(delta, t);
        const double r2 = dot3(r.data(), r.data());
        if (r2 > 1.e-12 && r2 < best)
        {
            best = r2;
            nearest = r;
        }
    }
    constexpr double width = 0.3;
    const auto shape = [&](const Grad3& r) {
        const double x = std::clamp((dot3(r.data(), r.data()) - best) / width, 0., 1.);
        const double y = 1 - x;
        return std::pair{y * y * y * (1 + 3 * x + 6 * x * x), -30 * x * x * y * y / width};
    };
    double total = 0;
    for (const auto& t : lattice->origins())
    {
        const auto r = plus(delta, t);
        if (dot3(r.data(), r.data()) > 1.e-12)
        {
            total += shape(r).first;
        }
    }
    const double radius = (r0[a] + r0[b]) * 0.5;
    const Projection p(mom.q[a], mom.q[b], mom.mu[a], mom.mu[b], mom.th[a], mom.th[b]);
    double average = 0;
    std::array<double, 27> energies{};
    int index = 0;
    for (const auto& offset : lattice->origins())
    {
        const auto origin = plus(delta, offset);
        if (dot3(origin.data(), origin.data()) < 1.e-12)
        {
            continue;
        }
        const double fraction = shape(origin).first / total;
        if (fraction == 0.)
        {
            continue;
        }
        double energy = 0;
        for (const auto& t : lattice->moment_translations())
        {
            const auto r = plus(origin, t);
            const double r2 = dot3(r.data(), r.data());
            if (r2 <= 1600.)
            {
                continue;
            }
            const double inv = 1 / std::sqrt(r2);
            const double inv3 = inv / r2;
            const double inv5 = inv3 / r2;
            double f3 = 0;
            double f5 = 0;
            double d3 = 0;
            double d5 = 0;
            double c3 = 0;
            double c5 = 0;
            damp(1 / inv, radius, kGfn2AesDmp3, f3, d3, c3);
            damp(1 / inv, radius, kGfn2AesDmp5, f5, d5, c5);
            const double field = (f3 - 1) * inv3;
            const double axial = (f5 - 1) * inv5;
            if constexpr (!derivative)
            {
                auto& pair = tensors[a * nat + b];
                for (int k = 0; k < 3; ++k)
                {
                    pair.field[k] += fraction * field * r[k];
                }
                for (int k = 0; k < 6; ++k)
                {
                    const int i = first_axis[k];
                    const int j = second_axis[k];
                    pair.hessian[k] += fraction * axial * ((i == j ? r2 : 0.) - 3 * r[i] * r[j]);
                }
            }
            else
            {
                const double v = dot3(p.vector.data(), r.data());
                const double q = rthr(p.tensor, r.data());
                const double m5 = r2 * p.trace - 3 * q;
                energy += field * v + axial * m5;
                const double chain = 0.5 * weight * fraction * (v * c3 * inv3 + m5 * c5 * inv5);
                dEdcn[a] += chain * dr0dcn[a];
                dEdcn[b] += chain * dr0dcn[b];
                const double radial = v * (d3 * inv * inv3 - 3 * field / r2) + m5 * (d5 * inv * inv5 - 5 * axial / r2) +
                                      2 * p.trace * axial;
                Grad3 dg{};
                thv(p.tensor, r.data(), dg.data());
                for (int k = 0; k < 3; ++k)
                {
                    dg[k] = radial * r[k] + field * p.vector[k] - 6 * axial * dg[k];
                }
                scatter(a, b, r, dg, weight * fraction);
            }
        }
        if constexpr (derivative)
        {
            energies[index++] = energy;
            average += fraction * energy;
        }
    }
    if constexpr (derivative)
    {
        // d(sum s_i E_i / sum s_i) includes (E_i - average) ds_i / sum s_i.
        if (index <= 1)
        {
            return;
        }
        index = 0;
        for (const auto& t : lattice->origins())
        {
            const auto r = plus(delta, t);
            const auto [value, slope] = shape(r);
            if (dot3(r.data(), r.data()) < 1.e-12 || value == 0.)
            {
                continue;
            }
            const double c = 2 * weight * slope * (energies[index++] - average) / total;
            scatter(a, b, r, r, c);
            scatter(a, b, nearest, nearest, -c);
        }
    }
}

// Split the generalized Ohno interaction at r^-3. In the real sum the
// inverse-power terms cancel analytically against the short correction.
// In reciprocal space the weights are 4π exp(-x)/(VG²) and 2π E1(x)/V.
// Field and Hessian use the same Gaussian split as the point kernel.
template <bool derivative>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the two passes share radial factors and shell weights
void GFN2::Evaluation::electrostatics()
{
    const double alpha = lattice->alpha();
    const double a2 = alpha * alpha;
    const double u0 = 2 * alpha / std::sqrt(kPi);
    if constexpr (!derivative)
    {
        gamma.assign(U(n_sh) * n_sh, 0.);
        tensors.assign(nat * nat, Multipole{});
    }
    for (int a = 0; a < n_at; ++a)
    {
        lattice->row(a, 40., [&](const internal::Image& image) {
            const int b = image.atom;
            const double weight = internal::Gfn2Lattice::weight(a, b);
            const auto& r = image.r;
            const double r2 = image.squared;
            const double length = std::sqrt(r2);
            const double inv = 1 / length;
            const double inv3 = inv / r2;
            const double inv5 = inv3 / r2;
            const double u = u0 * std::exp(-a2 * r2);
            const double erf = std::erf(alpha * length);
            const double long3 = erf * inv3 - u / r2;
            const double long5 = (long3 - 2. / 3. * a2 * u) / r2;
            const double radius = 0.5 * (r0[a] + r0[b]);
            double f3 = 0;
            double f5 = 0;
            double d3 = 0;
            double d5 = 0;
            double c3 = 0;
            double c5 = 0;
            damp(length, radius, kGfn2AesDmp3, f3, d3, c3);
            damp(length, radius, kGfn2AesDmp5, f5, d5, c5);
            const double field = f3 * inv3 - long3;
            const double diagonal = f5 * inv3 - long3;
            const double axial = f5 * inv5 - long5;
            double radial = 0;
            for (int i = sh0[a]; i < sh0[a + 1]; ++i)
            {
                for (int j = sh0[b]; j < sh0[b + 1]; ++j)
                {
                    const double h = 2 / (hardness[i] + hardness[j]);
                    const double ko = 1 / std::sqrt(r2 + h * h);
                    if constexpr (derivative)
                    {
                        radial += dn[i] * dn[j] * (-ko * ko * ko + long3 - 1.5 * h * h * long5);
                    }
                    else
                    {
                        gamma[U(i) * n_sh + j] += ko - erf * inv + 0.5 * h * h * long3;
                    }
                }
            }
            if constexpr (!derivative)
            {
                auto& p = tensors[a * nat + b];
                for (int k = 0; k < 3; ++k)
                {
                    p.field[k] += field * r[k];
                }
                for (int k = 0; k < 6; ++k)
                {
                    const int i = first_axis[k];
                    const int j = second_axis[k];
                    p.hessian[k] += (i == j ? diagonal : 0.) - 3 * axial * r[i] * r[j];
                }
            }
            else
            {
                const Projection p(mom.q[a], mom.q[b], mom.mu[a], mom.mu[b], mom.th[a], mom.th[b]);
                const double v = dot3(p.vector.data(), r.data());
                const double t = rthr(p.tensor, r.data());
                const double chain = 0.5 * weight * (c3 * inv3 * v + c5 * (inv3 * p.trace - 3 * inv5 * t));
                dEdcn[a] += chain * dr0dcn[a];
                dEdcn[b] += chain * dr0dcn[b];
                radial += v * (d3 * inv * inv3 - 3 * f3 * inv5 + 3 * long5) + p.trace * (d5 * inv * inv3 - 3 * axial) -
                          3 * t * (d5 * inv * inv5 - 5 * axial / r2 - 4. / 3. * a2 * a2 * u / r2);
                Grad3 dg{};
                thv(p.tensor, r.data(), dg.data());
                for (int k = 0; k < 3; ++k)
                {
                    dg[k] = radial * r[k] + field * p.vector[k] - 6 * axial * dg[k];
                }
                scatter(a, b, r, dg, weight);
            }
        });

        for (int b = 0; b <= a; ++b)
        {
            const auto delta = Grad3{xyz[a][0] - xyz[b][0], xyz[a][1] - xyz[b][1], xyz[a][2] - xyz[b][2]};
            far_field<derivative>(a, b, delta);
        }
    }
    const std::span waves{lattice->waves()};
    // The zero mode and self terms also apply to an empty reciprocal grid.
    for (std::size_t offset = 0; offset < waves.size() || offset == 0; offset += wave_block)
    {
        reciprocal_block<derivative>(waves.subspan(offset, std::min(wave_block, waves.size() - offset)), offset == 0);
    }
}

// exp(i G·(Ra-Rb)) = za conj(zb). Evaluate the trigonometric functions
// O(atoms * waves) times per pass. Tiling keeps scratch linear in atoms.
template <bool derivative>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): both passes contract the same phase and shell pairs
void GFN2::Evaluation::reciprocal_block(std::span<const internal::Wave> waves, bool first)
{
    const double alpha = lattice->alpha();
    const double a2 = alpha * alpha;
    const double u0 = 2 * alpha / std::sqrt(kPi);
    const double volume = lattice->volume();
    const double zero1 = first ? -kPi / (volume * a2) : 0.;
    // Finite part of 1/Gamma(s) at s=3/2 after removing the pole of
    // the zero Fourier mode: -psi(3/2) = EulerGamma + 2 log(2) - 2.
    const double zero3 = first ? 2 * kPi * (2 * std::log(2 * alpha) + std::numbers::egamma - 2) / volume : 0.;
    for (int a = 0; a < n_at; ++a)
    {
        const Grad3 r{xyz[a][0] - xyz[0][0], xyz[a][1] - xyz[0][1], xyz[a][2] - xyz[0][2]};
        for (std::size_t t = 0; t < waves.size(); ++t)
        {
            phases[a][t] = std::polar(1., dot3(waves[t].g.data(), r.data()));
        }
        for (int b = 0; b <= a; ++b)
        {
            const double weight = internal::Gfn2Lattice::weight(a, b);
            auto& pair = tensors[a * nat + b];
            const double self = first && a == b ? u0 : 0.;
            double sum1 = zero1 - self;
            double sum3 = zero3 - 2 * a2 * self / 3.;
            double charge = 0;
            double soft = 0;
            if constexpr (derivative)
            {
                for (int i = sh0[a]; i < sh0[a + 1]; ++i)
                {
                    for (int j = sh0[b]; j < sh0[b + 1]; ++j)
                    {
                        const double h = 2 / (hardness[i] + hardness[j]);
                        charge += dn[i] * dn[j];
                        soft += 0.5 * h * h * dn[i] * dn[j];
                    }
                }
                for (int d = 0; d < 3; ++d)
                {
                    strain[d] -= weight * (charge * zero1 - soft * zero3);
                }
            }
            else
            {
                for (int k : {0, 2, 5})
                {
                    pair.hessian[k] -= 2 * a2 * self / 3.;
                }
            }
            const Projection p(mom.q[a], mom.q[b], mom.mu[a], mom.mu[b], mom.th[a], mom.th[b]);
            for (std::size_t t = 0; t < waves.size(); ++t)
            {
                const auto& wave = waves[t];
                const auto& k = wave.g;
                const auto phase = phases[a][t] * std::conj(phases[b][t]);
                const double cs = phase.real();
                const double sn = phase.imag();
                if constexpr (!derivative)
                {
                    sum1 += wave.w * cs;
                    sum3 += wave.w3 * cs;
                    for (int d = 0; d < 3; ++d)
                    {
                        pair.field[d] += wave.w * sn * k[d];
                    }
                    for (int d = 0; d < 6; ++d)
                    {
                        pair.hessian[d] += wave.w * cs * k[first_axis[d]] * k[second_axis[d]];
                    }
                }
                else
                {
                    const double v = dot3(p.vector.data(), k.data());
                    const double q = charge + rthr(p.tensor, k.data());
                    const double amp = cs * q + sn * v;
                    const double phase_derivative = weight * (wave.w * (cs * v - sn * q) + sn * soft * wave.w3);
                    Grad3 dg{};
                    thv(p.tensor, k.data(), dg.data());
                    for (int d = 0; d < 3; ++d)
                    {
                        g[a][d] += phase_derivative * k[d];
                        g[b][d] -= phase_derivative * k[d];
                        strain[d] -= weight * (wave.w * amp - soft * wave.w3 * cs);
                        dg[d] = (amp * wave.slope - soft * wave.w * cs) * k[d] -
                                wave.w * (sn * p.vector[d] + 2 * cs * dg[d]);
                    }
                    internal::add_dyad(strain, dg, k, weight);
                }
            }
            if constexpr (!derivative)
            {
                for (int i = sh0[a]; i < sh0[a + 1]; ++i)
                {
                    for (int j = sh0[b]; j < sh0[b + 1]; ++j)
                    {
                        const double h = 2 / (hardness[i] + hardness[j]);
                        gamma[U(i) * n_sh + j] += sum1 - 0.5 * h * h * sum3 + (first && a == b ? 1 / h : 0.);
                        if (a != b)
                        {
                            gamma[U(j) * n_sh + i] = gamma[U(i) * n_sh + j];
                        }
                    }
                }
            }
        }
    }
}

template void GFN2::Evaluation::electrostatics<false>();
template void GFN2::Evaluation::electrostatics<true>();
} // namespace ATV::cpu::semiempirical
