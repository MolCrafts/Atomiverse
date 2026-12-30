/// @file cpu/scf/internal/hf3c_corrections.cpp
/// @brief Sure and Grimme, J. Comput. Chem. 34, 1672 (2013), doi:10.1002/jcc.23317.
#include "atomiverse/cpu/scf/internal/hf3c_corrections.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/dispersion/dftd3_tables.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"

namespace ATV::cpu::scf::internal
{
namespace
{
// HF/MINIX parameterization, authors' geometric counterpoise tables (2.02).
// The published missing energies, orbital exponents and R0 entries are
// single-precision data. Promote before averaging and evaluating the model.
// The fit uses separate Å/Bohr constants for coordinates and pair radii.
constexpr double kCoordinateBohr = 0.52917726;
constexpr double kRadiusBohr = 0.5291772083;
// The HF-3c fit uses the original D3 radii (Pyykkö–Atsumi, scaled by
// 4/3, in Bohr) and processed sqrt(0.5 * <r^4>/<r^2> * sqrt(Z)) table.
// Keep the tabulated rounding here, apart from the modern molecular defaults.
constexpr std::array<double, 55> kCovalent = {
    0,           0.80628308F, 1.15903197F, 3.02356173F, 2.36845659F, 1.94011865F, 1.88972601F, 1.78894056F,
    1.58736983F, 1.61256616F, 1.68815527F, 3.52748848F, 3.14954334F, 2.84718717F, 2.62041997F, 2.77159820F,
    2.57002732F, 2.49443835F, 2.41884923F, 4.43455700F, 3.88023730F, 3.35111422F, 3.07395437F, 3.04875805F,
    2.77159820F, 2.69600923F, 2.62041997F, 2.51963467F, 2.49443835F, 2.54483100F, 2.74640188F, 2.82199085F,
    2.74640188F, 2.89757982F, 2.77159820F, 2.87238349F, 2.94797246F, 4.76210950F, 4.20778980F, 3.70386304F,
    3.50229216F, 3.32591790F, 3.12434702F, 2.89757982F, 2.84718717F, 2.84718717F, 2.72120556F, 2.89757982F,
    3.09915070F, 3.22513231F, 3.17473967F, 3.17473967F, 3.09915070F, 3.32591790F, 3.30072128F};
const auto kBJ = [] {
    constexpr std::array<double, 55> moments = {
        0,           2.00734898F, 1.56637132F, 5.01986934F, 3.85379032F, 3.64446594F, 3.10492822F, 2.71175247F,
        2.59361680F, 2.38825250F, 2.21522516F, 6.58585536F, 5.46295967F, 5.65216669F, 4.88284902F, 4.29727576F,
        4.04108902F, 3.72932356F, 3.44677275F, 7.97762753F, 7.07623947F, 6.60844053F, 6.28791364F, 6.07728703F,
        5.54643096F, 5.80491167F, 5.58415602F, 5.41374528F, 5.28497229F, 5.22592821F, 5.09817141F, 6.12149689F,
        5.54083734F, 5.06696878F, 4.87005108F, 4.59089647F, 4.31176304F, 9.55461698F, 8.67396077F, 7.97210197F,
        7.43439917F, 6.58711862F, 6.19536215F, 6.01517290F, 5.81623410F, 5.65710424F, 5.52640661F, 5.44263305F,
        5.58285373F, 7.02081898F, 6.46815523F, 5.98089120F, 5.81686657F, 5.53321815F, 5.25477007F};
    std::vector<gpw::D3BJPair> pairs;
    pairs.reserve(54 * 55 / 2);
    for (int i = 1; i <= 54; ++i)
    {
        for (int j = 1; j <= i; ++j)
            pairs.emplace_back(3 * moments[i] * moments[j], 0.4171, 2.9149);
    }
    return pairs;
}();

struct Element
{
    double missing;
    double inverse_sqrt_virtual;
    double exponent;
    int shell;
};

const auto kElements = [] {
    constexpr std::array<float, 37> missing = {
        0,        .042400F,  .028324F,  .177871F,  .171596F,  .224237F,  .279950F,  .357906F,  .479012F,  .638518F,
        .832349F, 1.114110F, 1.271150F, 1.446950F, 1.610980F, 1.766610F, 1.988230F, 2.228450F, 2.487960F, .374252F,
        .460972F, .444886F,  .404993F,  .378406F,  .373439F,  .361245F,  .360014F,  .362928F,  .243801F,  .405299F,
        .396510F, .350021F,  .345779F,  .349532F,  .367305F,  .382008F,  .399709F};
    constexpr std::array<float, 37> s = {0,       1.2000F, 1.6469F, .6534F,  1.0365F, 1.3990F, 1.7210F, 2.0348F,
                                         2.2399F, 2.5644F, 2.8812F, .8675F,  1.1935F, 1.5143F, 1.7580F, 1.9860F,
                                         2.1362F, 2.3617F, 2.5796F, .9362F,  1.2112F, 1.2870F, 1.3416F, 1.3570F,
                                         1.3804F, 1.4761F, 1.5465F, 1.5650F, 1.5532F, 1.5781F, 1.7778F, 2.0675F,
                                         2.2702F, 2.4546F, 2.5680F, 2.7523F, 2.9299F};
    constexpr std::array<float, 37> p = {0,       0,       0,       .5305F,  .8994F,  1.2685F, 1.6105F, 1.9398F,
                                         2.0477F, 2.4022F, 2.7421F, .6148F,  .8809F,  1.1660F, 1.4337F, 1.6755F,
                                         1.7721F, 2.0176F, 2.2501F, .6914F,  .9329F,  .9828F,  1.0104F, .9947F,
                                         .9784F,  1.0641F, 1.1114F, 1.1001F, 1.0594F, 1.0527F, 1.2448F, 1.5073F,
                                         1.7680F, 1.9819F, 2.0548F, 2.2652F, 2.4617F};
    constexpr std::array<float, 10> d = {2.4341F, 2.6439F, 2.7809F, 2.9775F, 3.2208F,
                                         3.4537F, 3.6023F, 3.7017F, 3.8962F, 2.0477F};
    constexpr std::array<int, 37> count = {0,  1,  1,  5,  5,  5,  5,  5,  5,  5,  5,  9,  9,  14, 14, 14, 14, 14, 14,
                                           11, 11, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 32, 32, 32, 32, 32, 32};
    std::array<Element, 55> elements{};
    for (int i = 1; i <= 54; ++i)
    {
        // Rb–Xe use the lower homologue for gCP alone.
        const int z = i > 36 ? i - 18 : i;
        const double available = count[z] - 0.5 * z;
        double exponent = s[z];
        if (z >= 21 && z <= 30)
        {
            exponent = (exponent + p[z] + d[z - 21]) / 3;
        }
        else if (z > 2)
        {
            exponent = (exponent + p[z]) / 2;
        }
        elements[i] = {missing[z], available < 0.5 ? 0 : 1 / std::sqrt(available), 1.1526 * exponent,
                       z <= 2 ? 1 : (z <= 10 ? 2 : 3)};
    }
    return elements;
}();

struct ShortRange
{
    double scale;
    double decay;
};
const auto kShortRange = [] {
    std::array<std::array<ShortRange, 19>, 19> terms{};
    int index = 0;
    for (int i = 1; i <= 18; ++i)
    {
        for (int j = 1; j <= i; ++j)
        {
            const double radius = static_cast<float>(dispersion::tables::kR0abTri[index++]) / kRadiusBohr;
            terms[i][j] = terms[j][i] = {-0.03 * std::pow(i * j, 1.5), 0.7 * std::pow(radius, 0.75)};
        }
    }
    return terms;
}();
} // namespace

double slater_overlap(int n, int m, double a, double b, double distance_bohr)
{
    // In prolate coordinates the volume factor cancels both radial
    // denominators. Expand (mu+nu)^n (mu-nu)^m against exp(-p mu-q nu).
    // A_k integrates mu^k over [1,infinity), B_k integrates nu^k over [-1,1].
    // Both recurrences terminate at n+m <= 6. Around q=0 integrate the
    // exponential series by parity to avoid subtracting equal endpoints.
    const double x = a * distance_bohr;
    const double y = b * distance_bohr;
    const double p = 0.5 * (x + y);
    const double q = 0.5 * (x - y);
    std::array<double, 7> radial{};
    std::array<double, 7> angular{};
    radial[0] = std::exp(-p) / p;
    for (int k = 1; k <= n + m; ++k)
        radial[k] = radial[0] + k * radial[k - 1] / p;
    if (std::abs(q) < 2)
    {
        double term = 2;
        for (int t = 0; t < 28; ++t)
        {
            for (int k = t % 2; k <= n + m; k += 2)
                angular[k] += term / (t + k + 1);
            term *= -q / (t + 1);
            if (term == 0)
                break;
        }
    }
    else
    {
        const double low = std::exp(q);
        const double high = std::exp(-q);
        angular[0] = (low - high) / q;
        for (int k = 1; k <= n + m; ++k)
            angular[k] = ((k % 2 ? -low : low) - high + k * angular[k - 1]) / q;
    }
    constexpr int choose[4][4] = {{1}, {1, 1}, {1, 2, 1}, {1, 3, 3, 1}};
    constexpr int factorial[4] = {1, 2, 24, 720};
    double sum = 0;
    for (int i = 0; i <= n; ++i)
    {
        for (int j = 0; j <= m; ++j)
            sum += (j % 2 ? -1 : 1) * choose[n][i] * choose[m][j] * radial[n + m - i - j] * angular[i + j];
    }
    return 0.5 * sum * std::pow(x, n) * std::pow(y, m) * std::sqrt(x * y / (factorial[n] * factorial[m]));
}

AccReal HF3cCorrections::neighbor_cutoff() const { return std::sqrt(9000.0) * kCoordinateBohr; }

void HF3cCorrections::build(const BuildContext& ctx)
{
    workspace_.resize(ctx.frame.nlocal());
    (void)gpw::d3_molecular_reference();
}

void HF3cCorrections::launch(const LaunchContext& ctx)
{
    const NearestPairs pairs(ctx, NeighborListMode::Half, neighbor_cutoff(), "HF-3c");
    const auto numbers = ctx.frame.span(kAtom_atomic_number);
    auto& z = workspace_.z;
    auto& cn = workspace_.cn;
    const int n = ctx.frame.nlocal();
    if (static_cast<int>(z.size()) != n)
        throw std::runtime_error("HF-3c: rebuild after changing the number of atoms");
    for (int i = 0; i < n; ++i)
    {
        z[i] = numbers[i];
        if (z[i] < 1 || z[i] > 54)
            throw std::invalid_argument("HF-3c needs atomic_number from H through Xe");
    }
    std::ranges::fill(cn, 0.0);
    gcp_ = 0;
    srb_ = 0;
    for (int i = 0; i < n; ++i)
    {
        pairs.for_each(i, [&](int j, double, double, double, double distance_sq) {
            if (!(distance_sq > 0))
                throw std::invalid_argument("HF-3c requires distinct atomic positions");
            const double distance = std::sqrt(distance_sq);
            const double r = distance / kCoordinateBohr;
            if (r <= 40)
            {
                const double count = 1 / (1 + std::exp(-16 * ((kCovalent[z[i]] + kCovalent[z[j]]) / r - 1)));
                cn[i] += count;
                cn[j] += count;
            }
            if (r > 60)
                return;
            if (z[i] <= 18 && z[j] <= 18)
            {
                const auto& pair = kShortRange[z[i]][z[j]];
                srb_ += pair.scale * std::exp(-pair.decay * r);
            }
            const auto& a = kElements[z[i]];
            const auto& b = kElements[z[j]];
            const double overlap = slater_overlap(a.shell, b.shell, a.exponent, b.exponent, r);
            constexpr double eps = std::numeric_limits<double>::epsilon();
            if (overlap < eps * eps)
                return;
            const double common = std::exp(-1.1549 * std::pow(r, 1.1763)) / std::sqrt(overlap);
            const double ab = common * b.inverse_sqrt_virtual;
            const double ba = common * a.inverse_sqrt_virtual;
            if (ab >= eps)
                gcp_ += a.missing * ab;
            if (ba >= eps)
                gcp_ += b.missing * ba;
        });
    }
    gcp_ *= 0.1290;
    d3_ = workspace_.bj_energy(pairs, kBJ, 1, 0.8777, 1 / kCoordinateBohr);
    ctx.frame.meta.get(kEnergy) += (d3_ + gcp_ + srb_) * units::kHartreeInEv;
}
} // namespace ATV::cpu::scf::internal
