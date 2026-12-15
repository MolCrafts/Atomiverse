#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/internal/ewald.h"
#include "atomiverse/cpu/planewave/internal/pw_radial_derivatives.h"
#include "atomiverse/cpu/planewave/internal/xc_quadrature.h"
#include "atomiverse/cpu/planewave/qe_units.h"
#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/planewave/internal/frozen_functional_virial.cuh"
#include "atomiverse/cuda/planewave/internal/grid_map.cuh"
#include "atomiverse/cuda/planewave/internal/pw_forces.cuh"
#include "atomiverse/cuda/planewave/internal/xc_frozen_virial.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thrust/device_vector.h>
namespace ATV::cuda::pw::internal {
namespace dev = ::ATV::cuda::pw::internal;
namespace host = ::ATV::cpu::pw::internal;
using namespace ATV;
namespace {
constexpr int block = 256;
constexpr int aa[6] = {0, 1, 2, 0, 0, 1}, bb[6] = {0, 1, 2, 1, 2, 2};
void require(bool yes, const char* why) {
    if (!yes)
        throw std::runtime_error(why);
}
void blas_check(cublasStatus_t status) {
    require(status == CUBLAS_STATUS_SUCCESS, "total prototype cuBLAS");
}
struct LocalShell {
    double g;
    int begin, end;
};

// QE upflib/simpsn.f90 (simpson), including the even endpoint correction.
double radial_weight(const host::NcPotentialData& nc, size_t i) {
    const auto n = nc.r.size();
    double w = i == 0 || i + 1 == n ? 1 : (i % 2 ? 4 : 2);
    if (n % 2 == 0 && i + 3 >= n)
        w += i + 3 == n ? -.25 : (i + 2 == n ? 1 : .25);
    return nc.rab[i] * w / 3;
}

// One block per equal-radius run. The weighted samples contain the screened
// local potential times the radial Jacobian and Simpson coefficients.
template <bool Seed>
__global__ void local_fourier_shells(const LocalShell* shells,
                                     const double2* samples, size_t count,
                                     double z, double prefactor, double zero,
                                     double* values, double* slopes,
                                     const double* charge, double charge_zero) {
    const auto shell = shells[blockIdx.x];
    const double g = shell.g, g2 = g * g;
    double value = zero, slope = Seed ? charge_zero : 0;
    if (g2 >= 1e-16 || (Seed && g > 0)) {
        double v = 0, dv = 0;
        for (size_t i = threadIdx.x; i < count; i += block) {
            const auto sample = samples[i];
            const double x = g * sample.x;
            double j0, j1;
            if (x < .01) {
                // Avoid cancellation in (j0 - cos(x))/x near the origin.
                const double u = x * x;
                j0 = 1 - u * (1. / 6 - u * (1. / 120 - u / 5040));
                j1 = x * (1. / 3 - u * (1. / 30 - u * (1. / 840 - u / 45360)));
            } else {
                double sn, cs;
                sincos(x, &sn, &cs);
                j0 = sn / x;
                j1 = (j0 - cs) / x;
            }
            v += sample.y * j0;
            if constexpr (Seed)
                dv += charge[i] * j0;
            else
                dv -= sample.y * sample.x * j1;
        }
        using Sum = cub::BlockReduce<double, block>;
        __shared__ Sum::TempStorage v_storage, dv_storage;
        const double integral = Sum(v_storage).Sum(v);
        const double derivative = Sum(dv_storage).Sum(dv);
        if (!threadIdx.x) {
            const double screen = z * exp(-g2 / 4);
            if (g2 >= 1e-16)
                value = prefactor * (integral - screen / g2);
            if constexpr (Seed)
                slope = derivative;
            else
                slope = prefactor * (derivative + screen * (.5 + 2 / g2) / g);
        }
    }
    if (!threadIdx.x)
        for (int i = shell.begin; i < shell.end; ++i) {
            values[i] = value;
            if (slopes)
                slopes[i] = slope;
        }
}
__global__ void add_species(int count, const double2* phase, const double* v,
                            const double* rho, cufftDoubleComplex* local,
                            cufftDoubleComplex* density) {
    const int i = blockIdx.x * block + threadIdx.x;
    if (i < count) {
        local[i].x += v[i] * phase[i].x;
        local[i].y += v[i] * phase[i].y;
        density[i].x += rho[i] * phase[i].x;
        density[i].y += rho[i] * phase[i].y;
    }
}

__global__ void add_ionic(double* F, const double* ionic, int n) {
    int i = blockIdx.x * block + threadIdx.x;
    if (i < 3 * n)
        F[i] += ionic[i];
}
__global__ void sum_terms(dev::FrozenOperatorVirial* t) {
    int lane = threadIdx.x;
    if (lane >= 10)
        return;
    double value = 0;
    for (int i = 0; i < 6; ++i)
        value += lane ? t[i].virial_ha[lane - 1] : t[i].energy_ha;
    if (lane)
        t[6].virial_ha[lane - 1] = value;
    else
        t[6].energy_ha = value;
}
__global__ void publish_candidate(cuda::Frame target, const double* F,
                                  const dev::FrozenOperatorVirial* terms, int n,
                                  bool force, bool stress, double force_scale,
                                  double physical_energy_ev, double hartree_ev,
                                  const int* approved = nullptr,
                                  const FermiState* scf = nullptr) {
    if (approved && !*approved)
        return;
    const int i = blockIdx.x * block + threadIdx.x;
    if (force && i < n) {
        cuda::add_force(target.atoms.fx, i, F[3 * i] * force_scale,
                        target.force_fault);
        cuda::add_force(target.atoms.fy, i, F[3 * i + 1] * force_scale,
                        target.force_fault);
        cuda::add_force(target.atoms.fz, i, F[3 * i + 2] * force_scale,
                        target.force_fault);
    }
    if (i == 0) {
        target.scalars->energy +=
            scf ? scf->energy / cpu::pw::qe_units::rydberg_to_hartree
                      * cpu::pw::qe_units::rydberg_to_ev
                : physical_energy_ev;
        if (stress) {
            const int a[6] = {0, 1, 2, 0, 0, 1}, b[6] = {0, 1, 2, 1, 2, 2};
            for (int v = 0; v < 6; ++v)
                target.scalars->stress[v] +=
                    .5
                    * (terms[6].virial_ha[3 * a[v] + b[v]]
                       + terms[6].virial_ha[3 * b[v] + a[v]])
                    * hartree_ev;
        }
    }
}
} // namespace

// The two atomic transforms use the same j0(Gr). Retain the CPU finite
// parts at G=0, including the uniform share of species without PP_RHOATOM.
void DeviceDensity::seed_atomic_fields(const host::GVectorList& modes,
                                       const host::PWIons& ions) {
    std::vector<LocalShell> shells;
    for (int i = 0; i < ng0_; ++i) {
        const double g = modes.g[i].norm();
        require(std::isfinite(g), "nonfinite density momentum");
        if (shells.empty() || shells.back().g != g)
            shells.push_back({g, i, i + 1});
        else
            ++shells.back().end;
    }
    std::vector<double> zero;
    double total = 0;
    for (const auto& species : ions.species) {
        const auto& nc = *species;
        zero.push_back(nc.rho_atom.empty() ? nc.z_val
                                           : nc.integrate_radial(nc.rho_atom));
    }
    for (auto kind : ions.atom_species)
        total += zero.at(kind);
    const bool rescale = std::abs(total) > 1e-16;
    const double factor = (rescale ? ions.n_elec / total : 1.) / omega_;

    thrust::device_vector<LocalShell> runs(shells.begin(), shells.end());
    thrust::device_vector<double> local(ng0_), density(ng0_);
    thrust::device_vector<double2> phase(ng0_);
    auto ptr = [](auto& v) { return thrust::raw_pointer_cast(v.data()); };
    const auto bytes = ng0_ * sizeof(cufftDoubleComplex);
    ATV_CUDA_CHECK(cudaMemsetAsync(d_V_loc_G_, 0, bytes, stream_));
    ATV_CUDA_CHECK(cudaMemsetAsync(d_rho_G_, 0, bytes, stream_));
    for (size_t kind = 0; kind < ions.species.size(); ++kind) {
        const auto& nc = *ions.species[kind];
        std::vector<double2> structure(ng0_);
        bool present = false;
        for (size_t atom = 0; atom < ions.positions.size(); ++atom) {
            if (ions.atom_species[atom] != kind)
                continue;
            present = true;
            for (int i = 0; i < ng0_; ++i) {
                const double a = modes.g[i].dot(ions.positions[atom]);
                structure[i].x += std::cos(a);
                structure[i].y -= std::sin(a);
            }
        }
        if (!present)
            continue;
        const double v0 = host::nc_vloc_fourier_value(nc, 0, omega_);
        std::vector<double2> samples;
        std::vector<double> charge;
        for (size_t i = 0; i < nc.r.size(); ++i) {
            const double r = nc.r[i], w = radial_weight(nc, i);
            const double a = r * (r * nc.v_loc[i] + nc.z_val * std::erf(r));
            samples.push_back({r, a * w});
            charge.push_back(nc.rho_atom.empty() ? 0
                                                 : nc.rho_atom[i] * w * factor);
        }
        thrust::device_vector<double2> radial(samples.begin(), samples.end());
        thrust::device_vector<double> rho(charge.begin(), charge.end());
        ATV_CUDA_CHECK(cudaMemcpyAsync(ptr(phase), structure.data(),
                                       ng0_ * sizeof(double2),
                                       cudaMemcpyHostToDevice, stream_));
        local_fourier_shells<true><<<shells.size(), block, 0, stream_>>>(
            ptr(runs), ptr(radial), samples.size(), nc.z_val, 4 * M_PI / omega_,
            v0, ptr(local), ptr(density), ptr(rho),
            rescale ? zero[kind] * factor : 0.);
        ATV_CUDA_CHECK(cudaGetLastError());
        add_species<<<(ng0_ + block - 1) / block, block, 0, stream_>>>(
            ng0_, ptr(phase), ptr(local), ptr(density), d_V_loc_G_, d_rho_G_);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    if (!rescale) {
        const double uniform = ions.n_elec / omega_;
        ATV_CUDA_CHECK(cudaMemcpyAsync(d_rho_G_, &uniform, sizeof(double),
                                       cudaMemcpyHostToDevice, stream_));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
}

namespace {
__global__ void certificate_kernel(
    const FrozenOperatorVirial* terms, const double* force,
    const cufftDoubleComplex* reference, const cufftDoubleComplex* current,
    const cufftDoubleComplex* orbital, int ng0, int atoms, bool want_force,
    bool want_stress, FrozenDerivativeCertificate* out, double force_scale,
    double hartree_ev, double volume) {
    __shared__ double anti[256], delta[256];
    __shared__ int finite[256], same[256];
    int t = threadIdx.x;
    double maxanti = 0, diff = 0;
    int good = 1, unchanged = 1;
    if (want_force)
        for (int i = t; i < 3 * atoms; i += 256)
            good &= isfinite(force[i]) && isfinite(force[i] * force_scale);
    if (want_stress) {
        for (int i = t; i < 70; i += 256) {
            const auto& term = terms[i / 10];
            double v = i % 10 ? term.virial_ha[i % 10 - 1] : term.energy_ha;
            good &= isfinite(v);
        }
        if (t < 9) {
            int a = t / 3, b = t % 3;
            maxanti =
                fabs(terms[6].virial_ha[t] - terms[6].virial_ha[3 * b + a]);
            const double w =
                .5 * (terms[6].virial_ha[t] + terms[6].virial_ha[3 * b + a]);
            good &=
                isfinite(w * hartree_ev) && isfinite(w * hartree_ev / volume);
        }
    }
    for (int i = t; i < ng0; i += 256) {
        const auto r = reference[i], c = current[i], o = orbital[i];
        good &= isfinite(r.x) && isfinite(r.y) && isfinite(c.x) && isfinite(c.y)
                && isfinite(o.x) && isfinite(o.y);
        unchanged &= __double_as_longlong(r.x) == __double_as_longlong(c.x)
                     && __double_as_longlong(r.y) == __double_as_longlong(c.y);
        diff += (r.x - o.x) * (r.x - o.x) + (r.y - o.y) * (r.y - o.y);
    }
    anti[t] = maxanti;
    delta[t] = diff;
    finite[t] = good;
    same[t] = unchanged;
    __syncthreads();
    for (int step = 128; step; step /= 2) {
        if (t < step) {
            anti[t] = fmax(anti[t], anti[t + step]);
            delta[t] += delta[t + step];
            finite[t] &= finite[t + step];
            same[t] &= same[t + step];
        }
        __syncthreads();
    }
    if (t == 0)
        *out = {anti[0], delta[0], finite[0], same[0]};
}

__global__ void spin_domain_kernel(FrozenSpinDomainInput input,
                                   FrozenSpinDomainStatus* output) {
    __shared__ double minimum[2][256], polarization[256];
    __shared__ unsigned violations[256], finite[256];
    double lo[2] = {INFINITY, INFINITY}, zmax = 0;
    unsigned flags = 0, valid = 1;
    for (std::size_t i = threadIdx.x; i < static_cast<std::size_t>(input.count);
         i += blockDim.x) {
        const double a = input.rho[0][i], b = input.rho[1][i];
        valid &= isfinite(a) && isfinite(b);
        lo[0] = fmin(lo[0], a);
        lo[1] = fmin(lo[1], b);
        // This is an interior-domain qualification, not physical screening.
        // Floors/cutoff track the existing point law. Near-full polarization
        // lies outside the qualified interior for LSDA as well as GGA;
        // the latter explicitly regulates zeta at 1-1e-14.
        if (a <= 1e-15 || b <= 1e-15)
            flags |= 1u;
        const double pa = fmax(a, 0.), pb = fmax(b, 0.), total = pa + pb;
        valid &= isfinite(total);
        if (total <= 1e-12)
            flags |= 2u;
        if (total > 0 && isfinite(total)) {
            const double zeta = (pa - pb) / total;
            zmax = fmax(zmax, fabs(zeta));
            if (zeta <= (-1. + 1e-14) || zeta >= (1. - 1e-14))
                flags |= 4u;
        }
        if (input.gga) {
            double g[2][3];
            for (int s = 0; s < 2; ++s)
                for (int d = 0; d < 3; ++d) {
                    g[s][d] = input.gradient[s][d][i];
                    valid &= isfinite(g[s][d]);
                }
            const double aa =
                g[0][0] * g[0][0] + g[0][1] * g[0][1] + g[0][2] * g[0][2];
            const double bb =
                g[1][0] * g[1][0] + g[1][1] * g[1][1] + g[1][2] * g[1][2];
            const double ab =
                g[0][0] * g[1][0] + g[0][1] * g[1][1] + g[0][2] * g[1][2];
            const double average = .5 * (aa + bb), sigma = aa + 2 * ab + bb;
            valid &= isfinite(aa) && isfinite(bb) && isfinite(ab)
                     && isfinite(average) && isfinite(sigma);
            if (ab < -average || ab > average || sigma < 0)
                flags |= 8u;
        }
    }
    minimum[0][threadIdx.x] = lo[0];
    minimum[1][threadIdx.x] = lo[1];
    polarization[threadIdx.x] = zmax;
    violations[threadIdx.x] = flags;
    finite[threadIdx.x] = valid;
    __syncthreads();
    for (int step = 128; step; step /= 2) {
        if (threadIdx.x < step) {
            for (int s = 0; s < 2; ++s)
                minimum[s][threadIdx.x] = fmin(minimum[s][threadIdx.x],
                                               minimum[s][threadIdx.x + step]);
            polarization[threadIdx.x] = fmax(polarization[threadIdx.x],
                                             polarization[threadIdx.x + step]);
            violations[threadIdx.x] |= violations[threadIdx.x + step];
            finite[threadIdx.x] &= finite[threadIdx.x + step];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
        *output = {{minimum[0][0], minimum[1][0]},
                   polarization[0],
                   violations[0],
                   finite[0]};
}
struct FixedSpinChargePacket {
    double f_count[2]{}, orbital_charge[2]{}, rho_charge[2]{};
    int finite = 1, prefix_exact = 1;
};
struct DerivativePacket {
    FermiState scf;
    FermiState filling;
    FinalBandStatus bands[2];
    FrozenDerivativeCertificate certificate;
    FrozenSpinDomainStatus domain;
    FixedSpinChargePacket charge;
    double stress_ev_ang3[6];
    int dispersion_error;
    int approved;
};
// Merge before certification and publication. The frozen operator stores a
// full symmetric tensor, while D3 produces the six independent Voigt entries.
__global__ void add_dispersion(D3DeviceView correction,
                               DerivativePacket* packet, double* force,
                               int atoms, FrozenOperatorVirial* terms) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const double* d3 = correction.values;
    if (!i) {
        packet->dispersion_error = *correction.error;
        packet->scf.energy += d3[0];
        packet->scf.previous += d3[0];
        if (!isfinite(packet->scf.energy))
            packet->scf.failure = 1;
    }
    if (terms && i < 9) {
        constexpr int voigt[] = {0, 3, 4, 3, 1, 5, 4, 5, 2};
        terms[6].virial_ha[i] += d3[1 + voigt[i]];
    }
    if (force && i < 3 * atoms)
        force[i] += d3[7 + i];
}

__global__ void qualify_candidate(DerivativePacket* packet, bool spin,
                                  FixedSpinOccupations expected,
                                  bool fractional,
                                  const FrozenOperatorVirial* terms,
                                  double hartree_ev, double volume) {
    const auto& cert = packet->certificate;
    bool valid = !packet->dispersion_error && cert.finite
                 && cert.reference_unchanged
                 && isfinite(cert.density_mismatch_squared)
                 && cert.max_antisymmetric_ha <= 1e-9;
    valid &= packet->bands[0].complete && (!spin || packet->bands[1].complete)
             && !packet->filling.failure && !packet->scf.failure;
    if (spin) {
        const auto& charge = packet->charge;
        valid &= charge.finite && (fractional || charge.prefix_exact);
        for (int channel = 0; channel < 2; ++channel) {
            const double count =
                fractional ? charge.f_count[channel]
                           : (channel ? expected.beta : expected.alpha);
            valid &= fabs(charge.f_count[channel] - count) < 1e-8
                     && fabs(charge.orbital_charge[channel] - count) < 1e-8
                     && fabs(charge.rho_charge[channel] - count) < 1e-8;
        }
        if (terms)
            valid &= packet->domain.finite && !packet->domain.violations;
    }
    if (terms && valid) {
        constexpr int row[] = {0, 1, 2, 0, 0, 1};
        constexpr int col[] = {0, 1, 2, 1, 2, 2};
        for (int lane = 0; lane < 6; ++lane)
            packet->stress_ev_ang3[lane] =
                .5
                * (terms[6].virial_ha[3 * row[lane] + col[lane]]
                   + terms[6].virial_ha[3 * col[lane] + row[lane]])
                * hartree_ev / volume;
    }
    packet->approved = valid;
}
__global__ void sum_spin_density(const cufftDoubleComplex* a,
                                 const cufftDoubleComplex* b,
                                 cufftDoubleComplex* total, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        total[i] = {a[i].x + b[i].x, a[i].y + b[i].y};
}
__global__ void certify_spin_reference(const cufftDoubleComplex* before_a,
                                       const cufftDoubleComplex* before_b,
                                       const cufftDoubleComplex* after_a,
                                       const cufftDoubleComplex* after_b, int n,
                                       FrozenDerivativeCertificate* packet) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        auto a = before_a[i], b = before_b[i], c = after_a[i], d = after_b[i];
        if (__double_as_longlong(a.x) != __double_as_longlong(c.x)
            || __double_as_longlong(a.y) != __double_as_longlong(c.y)
            || __double_as_longlong(b.x) != __double_as_longlong(d.x)
            || __double_as_longlong(b.y) != __double_as_longlong(d.y))
            atomicAnd(&packet->reference_unchanged, 0);
    }
}
__global__ void fixed_spin_charge_packet(const cufftDoubleComplex* C,
                                         const double* f, int ng, int nb,
                                         FixedSpinOccupations occupied,
                                         const cufftDoubleComplex* ra,
                                         const cufftDoubleComplex* rb, int zero,
                                         double omega,
                                         FixedSpinChargePacket* out) {
    if (threadIdx.x || blockIdx.x)
        return;
    FixedSpinChargePacket v{};
    const int count[2] = {occupied.alpha, occupied.beta};
    for (int spin = 0; spin < 2; ++spin) {
        for (int b = 0; b < nb; ++b) {
            int band = spin * nb + b;
            double occ = f[band], expected = b < count[spin] ? 1. : 0.;
            v.finite &= isfinite(occ) && occ >= 0 && occ <= 1;
            v.prefix_exact &=
                __double_as_longlong(occ) == __double_as_longlong(expected);
            v.f_count[spin] += occ;
            double norm = 0;
            for (int g = 0; g < ng; ++g) {
                auto c = C[std::size_t(band) * ng + g];
                norm += c.x * c.x + c.y * c.y;
            }
            v.orbital_charge[spin] += occ * norm;
        }
        auto rho = spin ? rb[zero] : ra[zero];
        v.rho_charge[spin] = omega * rho.x;
        v.finite &=
            isfinite(rho.x) && isfinite(rho.y) && isfinite(v.f_count[spin])
            && isfinite(v.orbital_charge[spin]) && isfinite(v.rho_charge[spin]);
    }
    *out = v;
}
} // namespace
void classify_frozen_spin_domain(FrozenSpinDomainInput input,
                                 FrozenSpinDomainStatus* output,
                                 cudaStream_t stream) {
    if (input.count <= 0 || !input.rho[0] || !input.rho[1] || !output)
        throw std::invalid_argument("spin XC domain input/status shape");
    if (input.gga)
        for (int s = 0; s < 2; ++s)
            for (int d = 0; d < 3; ++d)
                if (!input.gradient[s][d])
                    throw std::invalid_argument(
                        "spin XC domain gradient shape");
    spin_domain_kernel<<<1, 256, 0, stream>>>(input, output);
    ATV_CUDA_CHECK(cudaGetLastError());
}
void certify_frozen_derivatives(
    const FrozenOperatorVirial* terms, const double* force,
    const cufftDoubleComplex* reference, const cufftDoubleComplex* current,
    const cufftDoubleComplex* orbital, int ng0, int atoms, bool want_force,
    bool want_stress, FrozenDerivativeCertificate* out, double force_scale,
    double hartree_ev, double volume, cudaStream_t stream) {
    if (ng0 < 0 || atoms < 0 || !out
        || (ng0 && (!reference || !current || !orbital))
        || (want_force && atoms && !force) || (want_stress && !terms))
        throw std::invalid_argument("certificate shape/input");
    certificate_kernel<<<1, 256, 0, stream>>>(
        terms, force, reference, current, orbital, ng0, atoms, want_force,
        want_stress, out, force_scale, hartree_ev, volume);
    ATV_CUDA_CHECK(cudaGetLastError());
}
struct FrozenFunctionalWorkspace::Impl {
    const cpu::Frame& frame;
    const AccReal volume_bohr;
    const int n_elec;
    cudaStream_t stream;
    int bands, ng, ng0, natoms;
    int packed_bands = 0, zero_index = -1;
    std::optional<FixedSpinOccupations> fixed_spin;
    bool polarized;
    cpu::xc::XCType functional;
    electronic::Smearing filling;
    double width_ha;
    bool need_force, need_stress;
    std::size_t bytes = 0;
    bool used = false;
    bool resident = false;
    D3DeviceView correction{};
    // Cold host sources and all readback destinations outlive release()'s drain.
    std::array<std::vector<double>, 3> G, q;
    std::vector<double> R, slope, couplings, positions, occupation, ionic_force;
    std::vector<LocalShell> shells;
    std::vector<std::vector<double2>> radial_samples;
    std::vector<cufftDoubleComplex> structure;
    std::vector<dev::FrozenProjectorColumn> columns;
    std::vector<dev::FrozenProjectorSpecies> projector_species;
    std::vector<int> atom_species;
    std::unique_ptr<host::EwaldSummation> ionic;
    FrozenFunctionalOutcome value;
    FrozenOperatorVirial ionic_term{}, host_total{};
    DerivativePacket *device_packet = nullptr, *host_packet = nullptr;
    std::size_t packet_bytes = 0;
    FrozenDerivativeCertificate* device_certificate = nullptr;
    std::vector<double> force_values;
    double* spectrum = nullptr;
    FrozenSpinDomainStatus* device_domain = nullptr;
    bool unsupported_domain = false;
    FixedSpinChargePacket* device_spin_charge = nullptr;
    std::vector<void*> memory;
    std::unique_ptr<dev::FFTPlan3D> base, quad;
    cublasHandle_t blas = nullptr;
    dev::FrozenReciprocalView Gview{}, qview{};
    dev::FrozenLocalDeviceView local{};
    dev::FrozenNonlocalDeviceGeometry nonlocal{};
    dev::FrozenNonlocalDeviceScratch nl_scratch{};
    int *dh = nullptr, *dk = nullptr, *dl = nullptr, *d_atom_species = nullptr;
    cufftDoubleComplex *dC = nullptr, *rho_orb = nullptr, *rho_ref = nullptr,
                       *half = nullptr, *qC = nullptr, *residual_work = nullptr;
    double *rho_acc = nullptr, *df = nullptr, *forces = nullptr,
           *d_ionic_force = nullptr, *device_norms = nullptr;
    dev::FrozenOperatorVirial* terms = nullptr;
    std::array<cufftDoubleComplex*, 2> rho_ref_spin{}, rho_orb_spin{};
    FrozenSpinWorkspaceView spin_xc{};
    FrozenLsdaWorkspaceView xc{};
    FrozenPbeWorkspaceView gga{};
    template <class T>
    T* allocate(std::size_t n) {
        T* p = nullptr;
        if (!n)
            return p;
        ATV_CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
        try {
            memory.push_back(p);
        } catch (...) {
            cudaFree(p);
            throw;
        }
        bytes += n * sizeof(T);
        return p;
    }
    template <class T>
    T* upload(const std::vector<T>& v) {
        T* p = allocate<T>(v.size());
        if (p)
            ATV_CUDA_CHECK(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(T),
                                           cudaMemcpyHostToDevice, stream));
        return p;
    }
    void release() noexcept {
        if (stream)
            cudaStreamSynchronize(stream);
        quad.reset();
        base.reset();
        if (blas)
            cublasDestroy(blas);
        blas = nullptr;
        for (auto* p : memory)
            cudaFree(p);
        memory.clear();
        if (host_packet)
            cudaFreeHost(host_packet);
    }
    Impl(const cpu::Frame& f, const host::PWIons& ions,
         const host::GVectorList& density_modes,
         const host::GVectorList& gamma_modes, int nb, cpu::xc::XCType type,
         electronic::Smearing kind, double width,
         std::optional<FixedSpinOccupations> spin, cudaStream_t s,
         bool want_force, bool want_stress, bool spin_fermi)
        : frame(f), volume_bohr(ions.vol_bohr), n_elec(ions.n_elec), stream(s),
          bands(nb), ng(gamma_modes.count()), ng0(density_modes.count()),
          natoms(f.nlocal()), fixed_spin(spin), polarized(spin || spin_fermi),
          functional(type), filling(kind), width_ha(width),
          need_force(want_force), need_stress(want_stress) {
        try {
            const bool filling_valid =
                fixed_spin
                    ? (filling == electronic::Smearing::none
                       && fixed_spin->alpha > 0 && fixed_spin->beta > 0
                       && fixed_spin->alpha <= bands
                       && fixed_spin->beta <= bands
                       && static_cast<long long>(fixed_spin->alpha)
                                  + fixed_spin->beta
                              == ions.n_elec)
                    : (filling == electronic::Smearing::none
                           ? ions.n_elec == 2LL * bands
                           : (filling == electronic::Smearing::fermi_dirac
                              && ions.n_elec > 0 && ions.n_elec <= 2LL * bands
                              && std::isfinite(width_ha) && width_ha > 0));
            require(
                (functional == cpu::xc::XCType::LSDA
                 || cpu::xc::is_pbe_family(functional))
                    && stream && bands > 0 && bands <= ng
                    && gamma_modes.kvec.norm_squared() == 0 && ng > 0 && ng0 > 0
                    && filling_valid
                    && (!spin_fermi
                        || (!fixed_spin
                            && filling == electronic::Smearing::fermi_dirac)),
                "frozen functional admission");
            require(!polarized || bands <= std::numeric_limits<int>::max() / 2,
                    "packed spin band-count overflow");
            packed_bands = polarized ? 2 * bands : bands;
            require(std::size_t(packed_bands)
                        <= std::numeric_limits<std::size_t>::max()
                               / std::size_t(ng) / sizeof(cufftDoubleComplex),
                    "packed coefficient extent overflow");
            if (polarized && need_force)
                require(1LL * ng * packed_bands
                            <= std::numeric_limits<int>::max(),
                        "packed force index overflow");
            value.spin_channels = polarized ? 2 : 1;
            if (polarized) {
                for (int i = 0; i < ng0; ++i)
                    if (density_modes.h[i] == 0 && density_modes.k[i] == 0
                        && density_modes.l[i] == 0) {
                        require(zero_index < 0, "duplicate density zero mode");
                        zero_index = i;
                    }
                require(zero_index >= 0, "missing density zero mode");
            }
            value.forces_requested = need_force;
            value.stress_requested = need_stress;
            if (need_force)
                force_values.resize(3 * natoms);
            occupation.assign(
                packed_bands,
                filling == electronic::Smearing::none && !fixed_spin ? 2. : 0.);
            if (fixed_spin) {
                for (int b = 0; b < fixed_spin->alpha; ++b)
                    occupation[b] = 1;
                for (int b = 0; b < fixed_spin->beta; ++b)
                    occupation[bands + b] = 1;
            }
            std::vector<Vec3> pos_ang;
            for (int i = 0; i < natoms; ++i) {
                pos_ang.push_back({f.span(kAtom_x)[i], f.span(kAtom_y)[i],
                                   f.span(kAtom_z)[i]});
                for (int a = 0; a < 3; ++a)
                    positions.push_back(ions.positions[i][a]);
            }
            ionic = std::make_unique<host::EwaldSummation>(
                pos_ang, ions.ionic_charges, f.box);
            ionic_term.energy_ha = ionic->total_energy();
            for (int v = 0; v < 6; ++v) {
                ionic_term.virial_ha[3 * aa[v] + bb[v]] = ionic->virial_ha()[v];
                ionic_term.virial_ha[3 * bb[v] + aa[v]] = ionic->virial_ha()[v];
            }
            for (const auto& F : ionic->forces_bohr())
                for (int a = 0; a < 3; ++a)
                    ionic_force.push_back(F[a]);
            atom_species.assign(ions.atom_species.begin(),
                                ions.atom_species.end());
            const auto local_extent = ions.species.size() * std::size_t(ng0);
            if (need_stress)
                structure.resize(local_extent);
            for (int i = 0; i < ng0; ++i) {
                const auto& g = density_modes.g[i];
                for (int a = 0; a < 3; ++a)
                    G[a].push_back(g[a]);
                const double norm = g.norm();
                require(std::isfinite(norm), "nonfinite density momentum");
                if (shells.empty() || shells.back().g != norm)
                    shells.push_back({norm, i, i + 1});
                else
                    shells.back().end = i + 1;
                if (need_stress)
                    for (int atom = 0; atom < natoms; ++atom) {
                        const auto phase = -g.dot(ions.positions[atom]);
                        auto& S =
                            structure[std::size_t(atom_species[atom]) * ng0
                                      + i];
                        S.x += std::cos(phase);
                        S.y += std::sin(phase);
                    }
            }
            const auto& gv = gamma_modes;
            for (int i = 0; i < ng; ++i)
                for (int a = 0; a < 3; ++a)
                    q[a].push_back((gv.g[i] + gv.kvec)[a]);
            for (const auto& nc : ions.species) {
                projector_species.push_back(
                    {R.size() / ng, couplings.size(), nc->n_proj()});
                couplings.insert(couplings.end(), nc->d_ij.begin(),
                                 nc->d_ij.end());
                for (int j = 0; j < nc->n_proj(); ++j) {
                    AccReal previous_q = -1;
                    host::ProjectorRadialJet jet{};
                    for (int i = 0; i < ng; ++i) {
                        const auto norm = (gv.g[i] + gv.kvec).norm();
                        if (norm != previous_q) {
                            jet = host::nc_projector_radial_jet(*nc, j, norm);
                            previous_q = norm;
                        }
                        R.push_back(jet.value);
                        if (need_stress)
                            slope.push_back(jet.slope_over_q);
                    }
                }
            }
            for (int atom = 0; atom < natoms; ++atom) {
                const int kind = atom_species[atom];
                const auto& nc = *ions.species[kind];
                for (int l = 0; l <= nc.l_max; ++l) {
                    int size = 0;
                    for (const auto& pr : nc.kb)
                        if (pr.l == l)
                            ++size;
                    for (int m = 0; m < 2 * l + 1; ++m) {
                        const int first = columns.size();
                        for (int j = 0; j < nc.n_proj(); ++j)
                            if (nc.kb[j].l == l)
                                columns.push_back(
                                    {atom, l, m, j, first, size, kind});
                    }
                }
            }
            base = std::make_unique<dev::FFTPlan3D>(
                density_modes.nx, density_modes.ny, density_modes.nz, stream);
            if (need_stress)
                quad = std::make_unique<dev::FFTPlan3D>(
                    host::xc_quadrature_dimension(density_modes.nx,
                                                  cpu::xc::is_gga(functional)),
                    host::xc_quadrature_dimension(density_modes.ny,
                                                  cpu::xc::is_gga(functional)),
                    host::xc_quadrature_dimension(density_modes.nz,
                                                  cpu::xc::is_gga(functional)),
                    stream);
            blas_check(cublasCreate(&blas));
            blas_check(cublasSetStream(blas, stream));
            blas_check(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_HOST));
            Gview = {upload(G[0]), upload(G[1]), upload(G[2]), ng0};
            qview = {upload(q[0]), upload(q[1]), upload(q[2]), ng};
            auto* values = allocate<double>(local_extent);
            auto* slopes =
                need_stress ? allocate<double>(local_extent) : nullptr;
            local = {values, slopes, upload(structure),
                     int(ions.species.size())};
            const auto* runs = upload(shells);
            radial_samples.resize(ions.species.size());
            for (size_t kind = 0; kind < ions.species.size(); ++kind) {
                const auto& nc = *ions.species[kind];
                // The finite G=0 part also validates the mesh and potential.
                const double zero =
                    host::nc_vloc_fourier_value(nc, 0, ions.vol_bohr);
                auto& samples = radial_samples[kind];
                const auto n = nc.r.size();
                samples.reserve(n);
                for (size_t i = 0; i < n; ++i) {
                    const double r = nc.r[i];
                    const double a =
                        r * (r * nc.v_loc[i] + nc.z_val * std::erf(r));
                    samples.push_back({r, a * radial_weight(nc, i)});
                }
                const auto offset = kind * ng0;
                const auto* radial = upload(samples);
                local_fourier_shells<false>
                    <<<shells.size(), block, 0, stream>>>(
                        runs, radial, n, nc.z_val,
                        4 * 3.14159265358979323846 / ions.vol_bohr, zero,
                        values + offset, slopes ? slopes + offset : nullptr,
                        nullptr, 0.);
                ATV_CUDA_CHECK(cudaGetLastError());
            }
            nonlocal = {qview,
                        upload(R),
                        upload(slope),
                        upload(couplings),
                        upload(positions),
                        upload(columns),
                        upload(projector_species),
                        int(projector_species.size()),
                        int(columns.size()),
                        4 * M_PI / std::sqrt(ions.vol_bohr)};
            const auto bc = std::size_t(columns.size()) * packed_bands;
            if (polarized && need_force)
                require(columns.size()
                            <= std::size_t(std::numeric_limits<int>::max())
                                   / packed_bands,
                        "packed projector force index overflow");
            nl_scratch = {
                allocate<cufftDoubleComplex>(std::size_t(ng) * columns.size()),
                allocate<cufftDoubleComplex>(bc),
                allocate<cufftDoubleComplex>(bc),
                allocate<cufftDoubleComplex>(bc)};
            dh = upload(density_modes.h);
            dk = upload(density_modes.k);
            dl = upload(density_modes.l);
            df = filling == electronic::Smearing::none
                     ? upload(occupation)
                     : allocate<double>(packed_bands);
            spectrum = allocate<double>(packed_bands);
            if (need_force) {
                d_atom_species = upload(atom_species);
                d_ionic_force = upload(ionic_force);
            }
            dC = allocate<cufftDoubleComplex>(std::size_t(ng) * packed_bands);
            if (need_force)
                qC = allocate<cufftDoubleComplex>(std::size_t(ng)
                                                  * packed_bands);
            residual_work =
                allocate<cufftDoubleComplex>(std::size_t(ng) * bands);
            device_norms = allocate<double>(2 * bands);
            rho_orb = allocate<cufftDoubleComplex>(ng0);
            rho_ref = allocate<cufftDoubleComplex>(ng0);
            if (polarized) {
                for (int channel = 0; channel < 2; ++channel) {
                    rho_ref_spin[channel] = allocate<cufftDoubleComplex>(ng0);
                    rho_orb_spin[channel] = allocate<cufftDoubleComplex>(ng0);
                }
            }
            half = allocate<cufftDoubleComplex>(base->nc());
            rho_acc = allocate<double>(base->nr());
            packet_bytes = sizeof(DerivativePacket)
                           + (need_force ? 3 * natoms * sizeof(double) : 0);
            device_packet = reinterpret_cast<DerivativePacket*>(
                allocate<unsigned char>(packet_bytes));
            ATV_CUDA_CHECK(cudaMallocHost(&host_packet, packet_bytes));
            ATV_CUDA_CHECK(
                cudaMemsetAsync(device_packet, 0, packet_bytes, stream));
            device_certificate = &device_packet->certificate;
            device_spin_charge = &device_packet->charge;
            device_domain = &device_packet->domain;
            if (need_force)
                forces = reinterpret_cast<double*>(device_packet + 1);
            if (need_stress) {
                terms = allocate<dev::FrozenOperatorVirial>(7);
                ATV_CUDA_CHECK(cudaMemcpyAsync(
                    terms + 5, &ionic_term, sizeof(dev::FrozenOperatorVirial),
                    cudaMemcpyHostToDevice, stream));
                if (polarized) {
                    for (int channel = 0; channel < 2; ++channel) {
                        spin_xc.scaled_density[channel] =
                            allocate<cufftDoubleComplex>(ng0);
                        spin_xc.rho[channel] = allocate<double>(quad->nr());
                        spin_xc.v[channel] = allocate<double>(quad->nr());
                    }
                    spin_xc.half = allocate<cufftDoubleComplex>(quad->nc());
                    spin_xc.epsilon = allocate<double>(quad->nr());
                    spin_xc.energy = allocate<double>(1);
                    spin_xc.energy_partials = allocate<double>(256);
                    spin_xc.virial_partials = allocate<double>(9 * 256);
                    spin_xc.output = terms + 4;
                    if (cpu::xc::is_gga(functional)) {
                        spin_xc.derivative = allocate<cufftDoubleComplex>(ng0);
                        for (int channel = 0; channel < 2; ++channel)
                            for (int axis = 0; axis < 3; ++axis) {
                                spin_xc.raw_gradient[channel][axis] =
                                    allocate<double>(quad->nr());
                                spin_xc.flux[channel][axis] =
                                    allocate<double>(quad->nr());
                            }
                    }
                } else {
                    xc = {allocate<cufftDoubleComplex>(ng0),
                          allocate<cufftDoubleComplex>(quad->nc()),
                          allocate<double>(quad->nr()),
                          allocate<double>(quad->nr()),
                          allocate<double>(quad->nr()),
                          allocate<double>(1),
                          allocate<double>(256),
                          allocate<double>(cpu::xc::is_gga(functional) ? 9 * 256
                                                                       : 256),
                          terms + 4};
                    if (cpu::xc::is_gga(functional)) {
                        gga = {xc.scaled_density,
                               allocate<cufftDoubleComplex>(ng0),
                               xc.half,
                               xc.rho,
                               xc.v,
                               xc.epsilon,
                               {},
                               {},
                               xc.energy,
                               xc.energy_partials,
                               xc.virial_partials,
                               xc.output};
                        for (int d = 0; d < 3; ++d) {
                            gga.raw_gradient[d] = allocate<double>(quad->nr());
                            gga.flux[d] = allocate<double>(quad->nr());
                        }
                    }
                }
            }
            ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
            value.explicit_device_bytes = bytes;
        } catch (...) {
            release();
            throw;
        }
    }
    ~Impl() { release(); }
    FrozenFinishResult finish(DeviceDensity& den, DeviceBandSolver& solver,
                              const cpu::pw::PWResult& reference,
                              std::vector<std::array<double, 3>>* force_out,
                              std::array<double, 6>* stress_out,
                              cuda::Frame* target) {
        require(!used, "derivative workspace already consumed");
        const double physical_energy_ev =
            reference.energy * cpu::pw::qe_units::rydberg_to_ev;
        require(std::isfinite(physical_energy_ev)
                    && std::isfinite(reference.energy_ha),
                "nonfinite physical reference energy");
        const double conversion = units::convert(
            1., units::Force::HartreePerBohr, units::Force::eVPerAngstrom);
        const double volume = frame.box.volume();
        require(std::isfinite(conversion) && std::isfinite(volume)
                    && volume > 0,
                "invalid publication units/volume");
        used = true;
        require(solver.stream() == stream && den.stream() == stream,
                "derivative stream mismatch");
        ATV_CUDA_CHECK(cudaMemcpyAsync(rho_ref, den.device_rho_G(),
                                       ng0 * sizeof(cufftDoubleComplex),
                                       cudaMemcpyDeviceToDevice, stream));
        std::optional<SpinDensityDeviceView> spin_view;
        require(den.spin_polarized() == polarized, "frozen density spin shape");
        den.hartree();
        if (polarized) {
            spin_view = den.spin_density_device_view();
            require(spin_view->count == ng0 && spin_view->stream == stream,
                    "spin density view shape/stream mismatch");
            for (int channel = 0; channel < 2; ++channel)
                ATV_CUDA_CHECK(cudaMemcpyAsync(
                    rho_ref_spin[channel], spin_view->rho[channel],
                    ng0 * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToDevice,
                    stream));
            den.exchange_correlation_spin();
        } else {
            den.exchange_correlation();
            den.assemble_veff();
        }
        solver.bind_kpoint(0);
        for (int channel = 0; channel < value.spin_channels; ++channel) {
            if (polarized)
                den.assemble_veff_spin(channel);
            solver.enqueue_final_bands(
                {ng,
                 bands,
                 dC + std::size_t(channel) * ng * bands,
                 residual_work,
                 device_norms,
                 {}},
                spectrum + channel * bands, device_packet->bands + channel,
                resident && !polarized
                    && filling == electronic::Smearing::none);
        }
        if (filling == electronic::Smearing::fermi_dirac)
            solver.fill_fermi(spectrum, df, &device_packet->filling, bands,
                              value.spin_channels, n_elec, width_ha, stream);
        solver.bind_grids(rho_acc, den.effective_potential());
        try {
            for (int channel = 0; channel < value.spin_channels; ++channel) {
                ATV_CUDA_CHECK(cudaMemsetAsync(
                    rho_acc, 0, base->nr() * sizeof(double), stream));
                solver.accumulate_device_density(
                    dC + std::size_t(channel) * ng * bands,
                    df + channel * bands, volume_bohr);
                base->r2c(rho_acc, half);
                gather_halfcomplex_to_g(
                    half, dh, dk, dl, ng0,
                    polarized ? rho_orb_spin[channel] : rho_orb, base->nx(),
                    base->ny(), base->nz(), 1. / base->nr(), stream);
            }
        } catch (...) {
            solver.bind_grids(den.density_accumulator(),
                              den.effective_potential());
            throw;
        }
        solver.bind_grids(den.density_accumulator(), den.effective_potential());
        if (polarized) {
            sum_spin_density<<<(ng0 + block - 1) / block, block, 0, stream>>>(
                rho_orb_spin[0], rho_orb_spin[1], rho_orb, ng0);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        const FrozenBandDeviceView state{dC, df, packed_bands, 1};
        project_frozen_nonlocal(nonlocal, state, nl_scratch, blas, stream);
        if (need_force) {
            ATV_CUDA_CHECK(cudaMemsetAsync(
                forces, 0, 3 * natoms * sizeof(double), stream));
            accumulate_local_forces_device(rho_orb, Gview.x, Gview.y, Gview.z,
                                           local.value, nonlocal.positions,
                                           d_atom_species, ng0, natoms,
                                           volume_bohr, forces, stream);
            accumulate_projected_nonlocal_forces(nonlocal, state, nl_scratch,
                                                 qC, blas, forces, stream);
            add_ionic<<<(3 * natoms + block - 1) / block, block, 0, stream>>>(
                forces, d_ionic_force, natoms);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        if (need_stress) {
            ATV_CUDA_CHECK(cudaMemsetAsync(
                terms, 0, 5 * sizeof(FrozenOperatorVirial), stream));
            kinetic_frozen_virial(qview, state, terms, stream);
            hartree_frozen_virial(Gview, rho_orb, volume_bohr, terms + 1,
                                  stream);
            local_potential_frozen_virial(Gview, rho_orb, volume_bohr, local,
                                          terms + 2, stream);
            add_projected_nonlocal_virial(nonlocal, state, nl_scratch, blas,
                                          terms + 3, stream);
            if (polarized)
                evaluate_spin_frozen_virial(functional, *quad, dh, dk, dl,
                                            Gview.x, Gview.y, Gview.z, ng0,
                                            rho_orb_spin[0], rho_orb_spin[1], 1,
                                            volume_bohr, spin_xc, stream);
            else if (cpu::xc::is_gga(functional))
                evaluate_pbe_frozen_virial(
                    functional, *quad, dh, dk, dl, Gview.x, Gview.y, Gview.z,
                    ng0, rho_orb, 1, volume_bohr, gga, stream);
            else
                evaluate_lsda_frozen_virial(*quad, dh, dk, dl, ng0, rho_orb, 1,
                                            volume_bohr, xc, stream);
            sum_terms<<<1, 32, 0, stream>>>(terms);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        if (correction.values) {
            const int count = std::max(9, 3 * natoms);
            add_dispersion<<<(count + block - 1) / block, block, 0, stream>>>(
                correction, device_packet, forces, natoms, terms);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        certify_frozen_derivatives(terms, forces, rho_ref, den.device_rho_G(),
                                   rho_orb, ng0, natoms, need_force,
                                   need_stress, device_certificate, conversion,
                                   units::kHartreeInEv, volume, stream);
        if (polarized) {
            certify_spin_reference<<<(ng0 + block - 1) / block, block, 0,
                                     stream>>>(
                rho_ref_spin[0], rho_ref_spin[1], spin_view->rho[0],
                spin_view->rho[1], ng0, device_certificate);
            ATV_CUDA_CHECK(cudaGetLastError());
            fixed_spin_charge_packet<<<1, 1, 0, stream>>>(
                dC, df, ng, bands, fixed_spin.value_or(FixedSpinOccupations{}),
                rho_orb_spin[0], rho_orb_spin[1], zero_index, volume_bohr,
                device_spin_charge);
            ATV_CUDA_CHECK(cudaGetLastError());
            if (need_stress) {
                FrozenSpinDomainInput domain{
                    {spin_xc.rho[0], spin_xc.rho[1]},
                    {},
                    quad->nr(),
                    cpu::xc::is_pbe_family(functional)};
                for (int channel = 0; channel < 2; ++channel)
                    for (int d = 0; d < 3; ++d)
                        domain.gradient[channel][d] =
                            spin_xc.raw_gradient[channel][d];
                classify_frozen_spin_domain(domain, device_domain, stream);
            }
        }
        qualify_candidate<<<1, 1, 0, stream>>>(
            device_packet, polarized,
            fixed_spin.value_or(FixedSpinOccupations{}),
            filling == electronic::Smearing::fermi_dirac, terms,
            units::kHartreeInEv, volume);
        ATV_CUDA_CHECK(cudaGetLastError());
        if (target) {
            publish_candidate<<<(natoms + block - 1) / block, block, 0,
                                stream>>>(
                *target, forces, terms, natoms, need_force, need_stress,
                conversion, physical_energy_ev, units::kHartreeInEv,
                &device_packet->approved,
                resident ? &device_packet->scf : nullptr);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(host_packet, device_packet,
                            force_out ? packet_bytes : sizeof(DerivativePacket),
                            cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto& host_certificate = host_packet->certificate;
        if (host_packet->dispersion_error)
            throw std::invalid_argument("PW D3: coincident atoms");
        require(!host_packet->scf.failure, "Gamma SCF failed");
        const auto& host_spin_charge = host_packet->charge;
        const auto& host_domain = host_packet->domain;
        require(host_certificate.finite && host_certificate.reference_unchanged
                    && std::isfinite(host_certificate.density_mismatch_squared),
                "accepted density/reference certificate failed");
        value.auxiliary = host_packet->bands[0];
        value.auxiliary_electron_count = n_elec;
        if (filling == electronic::Smearing::fermi_dirac) {
            require(!host_packet->filling.failure,
                    "invalid final Fermi filling");
            value.auxiliary_mu_ha = host_packet->filling.mu;
            value.auxiliary_entropy =
                -host_packet->filling.entropy_energy / width_ha;
            value.auxiliary_electron_count = host_packet->filling.charge;
        }
        if (polarized) {
            require(host_spin_charge.finite
                        && (!fixed_spin || host_spin_charge.prefix_exact),
                    "fixed spin occupation/charge certificate failed");
            for (int channel = 0; channel < 2; ++channel) {
                const auto& status = host_packet->bands[channel];
                value.spin_auxiliary[channel] = status;
                value.auxiliary.complete &= status.complete;
                value.auxiliary.max_residual_ha = std::max(
                    value.auxiliary.max_residual_ha, status.max_residual_ha);
                value.auxiliary.max_normalization_error =
                    std::max(value.auxiliary.max_normalization_error,
                             status.max_normalization_error);
                value.fixed_device_f_count[channel] =
                    host_spin_charge.f_count[channel];
                value.spin_orbital_electrons[channel] =
                    host_spin_charge.orbital_charge[channel];
                value.spin_rho_G0_electrons[channel] =
                    host_spin_charge.rho_charge[channel];
            }
            value.fixed_spin_prefix_exact = fixed_spin.has_value();
        }
        require(value.auxiliary.complete,
                "independent final eigenstate incomplete");
        if (polarized && need_stress) {
            value.spin_domain = host_domain;
            value.spin_domain_evaluated = true;
            require(host_domain.finite, "nonfinite orbital spin XC domain");
            if (host_domain.violations) {
                unsupported_domain = true;
                return FrozenFinishResult::unsupported_domain;
            }
        }
        require(host_packet->approved,
                "derivative finite/antisymmetry/reference certificate failed");
        value.certificate = host_certificate;
        std::vector<std::array<double, 3>> forces_ev(force_out ? natoms : 0);
        if (force_out) {
            const auto* packed =
                reinterpret_cast<const double*>(host_packet + 1);
            for (int atom = 0; atom < natoms; ++atom)
                for (int axis = 0; axis < 3; ++axis)
                    forces_ev[atom][axis] =
                        packed[3 * atom + axis] * conversion;
            *force_out = std::move(forces_ev);
        }
        if (stress_out && !target)
            std::copy_n(host_packet->stress_ev_ang3, 6, stress_out->begin());
        value.computed = true;
        value.published = true;
        return FrozenFinishResult::complete;
    }
    void commit_fallback(DeviceDensity& den, const cpu::pw::PWResult& reference,
                         const std::vector<std::array<double, 3>>& force_ev,
                         const std::array<double, 6>& sigma,
                         cuda::Frame* target) {
        require(used && unsupported_domain && !value.computed
                    && !value.published,
                "fallback requires finite unsupported uncommitted candidate");
        require(den.stream() == stream, "fallback borrowed stream mismatch");
        const double energy_ev =
            reference.energy * cpu::pw::qe_units::rydberg_to_ev;
        const double conversion = units::kHartreePerBohrInEvPerAngstrom;
        const double volume = frame.box.volume();
        require(std::isfinite(energy_ev) && std::isfinite(reference.energy_ha)
                    && std::isfinite(volume) && volume > 0
                    && std::isfinite(conversion),
                "nonfinite fallback physical reference/units");
        require(!need_force
                    || force_ev.size() == static_cast<std::size_t>(natoms),
                "fallback force candidate shape");
        if (need_force)
            for (int i = 0; i < natoms; ++i)
                for (int a = 0; a < 3; ++a) {
                    require(std::isfinite(force_ev[i][a]),
                            "nonfinite fallback force");
                    force_values[3 * i + a] = force_ev[i][a] / conversion;
                    require(std::isfinite(force_values[3 * i + a]),
                            "nonfinite fallback converted force");
                }
        host_total = {};
        if (need_stress)
            for (int lane = 0; lane < 6; ++lane) {
                const double extensive = sigma[lane] * volume;
                const double w = extensive / units::kHartreeInEv;
                require(std::isfinite(sigma[lane]) && std::isfinite(extensive)
                            && std::isfinite(w),
                        "nonfinite fallback stress/virial conversion");
                host_total.virial_ha[3 * aa[lane] + bb[lane]] = w;
                host_total.virial_ha[3 * bb[lane] + aa[lane]] = w;
            }
        // Upload sources and certificate destination are owner members, alive
        // through the normal fence and release()'s exceptional drain.
        if (need_force)
            ATV_CUDA_CHECK(cudaMemcpyAsync(forces, force_values.data(),
                                           3 * natoms * sizeof(double),
                                           cudaMemcpyHostToDevice, stream));
        if (need_stress)
            ATV_CUDA_CHECK(cudaMemcpyAsync(terms + 6, &host_total,
                                           sizeof(host_total),
                                           cudaMemcpyHostToDevice, stream));
        certify_frozen_derivatives(terms, forces, rho_ref, den.device_rho_G(),
                                   rho_orb, ng0, natoms, need_force,
                                   need_stress, device_certificate, conversion,
                                   units::kHartreeInEv, volume, stream);
        const auto current = den.spin_density_device_view();
        require(current.count == ng0 && current.stream == stream,
                "fallback accepted spin view shape/stream mismatch");
        certify_spin_reference<<<(ng0 + block - 1) / block, block, 0, stream>>>(
            rho_ref_spin[0], rho_ref_spin[1], current.rho[0], current.rho[1],
            ng0, device_certificate);
        ATV_CUDA_CHECK(cudaGetLastError());
        auto& host_certificate = host_packet->certificate;
        ATV_CUDA_CHECK(cudaMemcpyAsync(&host_certificate, device_certificate,
                                       sizeof(host_certificate),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        // The symmetric nine lanes above are reconstructed from legacy six
        // sigma, not qualification of a native nine-component derivative.
        require(host_certificate.finite && host_certificate.reference_unchanged
                    && std::isfinite(host_certificate.density_mismatch_squared),
                "fallback finite/reference certificate failed");
        if (target) {
            publish_candidate<<<(natoms + block - 1) / block, block, 0,
                                stream>>>(*target, forces, terms, natoms,
                                          need_force, need_stress, conversion,
                                          energy_ev, units::kHartreeInEv);
            ATV_CUDA_CHECK(cudaGetLastError());
            ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        value.certificate = host_certificate;
        value.computed = true;
        value.published = true;
        value.legacy_fallback = true;
    }
};
FrozenFunctionalWorkspace::FrozenFunctionalWorkspace(
    const cpu::Frame& f, const host::PWIons& ions,
    const host::GVectorList& density_modes,
    const host::GVectorList& gamma_modes, int b, cpu::xc::XCType type,
    electronic::Smearing kind, double width,
    std::optional<FixedSpinOccupations> spin, cudaStream_t stream, bool force,
    bool stress, bool spin_fermi)
    : impl_(std::make_unique<Impl>(f, ions, density_modes, gamma_modes, b, type,
                                   kind, width, spin, stream, force, stress,
                                   spin_fermi)) {}
FrozenFunctionalWorkspace::~FrozenFunctionalWorkspace() = default;
FermiState*
FrozenFunctionalWorkspace::scf_destination(D3DeviceView correction) {
    impl_->correction = correction;
    impl_->resident = true;
    return &impl_->device_packet->scf;
}
FermiState FrozenFunctionalWorkspace::scf_result() const {
    return impl_->host_packet->scf;
}
FrozenFinishResult FrozenFunctionalWorkspace::finish(
    DeviceDensity& den, DeviceBandSolver& solver, const cpu::pw::PWResult& r,
    std::vector<std::array<double, 3>>* f, std::array<double, 6>* w,
    cuda::Frame* target) {
    return impl_->finish(den, solver, r, f, w, target);
}
void FrozenFunctionalWorkspace::commit_fallback(
    DeviceDensity& den, const cpu::pw::PWResult& result,
    const std::vector<std::array<double, 3>>& force,
    const std::array<double, 6>& sigma, cuda::Frame* target) {
    impl_->commit_fallback(den, result, force, sigma, target);
}
FrozenCandidateView FrozenFunctionalWorkspace::candidate() const {
    require(impl_->value.computed && !impl_->value.legacy_fallback,
            "native candidate is not certified");
    FrozenCandidateView view{{impl_->dC, impl_->df, impl_->packed_bands, 1},
                             impl_->rho_ref,
                             impl_->rho_orb,
                             impl_->terms,
                             impl_->forces,
                             impl_->value};
    view.reference_spin_density = {impl_->rho_ref_spin[0],
                                   impl_->rho_ref_spin[1]};
    view.orbital_spin_density = {impl_->rho_orb_spin[0],
                                 impl_->rho_orb_spin[1]};
    view.fixed_spin = impl_->fixed_spin;
    view.live_bands = impl_->bands;
    return view;
}
} // namespace ATV::cuda::pw::internal
