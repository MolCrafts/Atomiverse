/// @file src/cpu/semiempirical/slater_koster_set.cpp
/// @brief Simple SKF format (DFTB.org, Format of the Slater-Koster files).
#include "atomiverse/cpu/semiempirical/slater_koster_set.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_tables.h"

namespace ATV::cpu::semiempirical
{
namespace
{
using namespace basis_data;
struct PairData
{
    Dftb3obPair table{};
    std::vector<Dftb3obSkPoint> samples;
    std::vector<double> spline;
};

class Skf
{
  public:
    explicit Skf(const std::filesystem::path& file) : file_(file.string()), input_(file)
    {
        if (!input_)
            fail("cannot open ordered pair");
    }

    void read(int a, int b, Dftb3obElement& atom, PairData& data)
    {
        auto& p = data.table;
        p.z_a = a;
        p.z_b = b;
        const auto header = numbers(2, 3);
        p.grid = header[0];
        // The last declared point is omitted before the one-Bohr continuation.
        p.n_grid = count(header[1]) - 1;
        if (p.grid <= 0 || p.n_grid < 8 || !std::isfinite(p.grid * p.n_grid))
            fail("need a positive grid spacing and eight interpolation points");
        if (header[2] < 0 || header[2] > 2 || std::trunc(header[2]) != header[2])
            fail("unsupported shell count");
        if (a == b)
        {
            const auto e = numbers(10);
            if (e[0] != 0 || e[7] != 0 || (a == 1 && e[8] != 0))
                fail("only H(s) and C/N/O(s,p) channels are supported");
            if (e[6] <= 0 || e[8] < 0 || e[8] > 6 || e[9] < 0 || e[9] > 2 || e[8] + e[9] <= 0 ||
                std::trunc(e[8] + e[9]) != e[8] + e[9])
                fail("invalid Hubbard U or neutral occupations");
            atom = {a, symbol(a), a == 1 ? 1 : 4, e[8] + e[9], e[2], e[1], e[6], p.grid * p.n_grid};
        }
        numbers(20); // mass and polynomial fields, superseded by Spline
        grid(data);
        spline(data);
    }

    void grid(PairData& data)
    {
        auto& p = data.table;
        // Legacy sets can include additional samples beyond the declared grid,
        // one for each leading 20*1.0 placeholder in the inaccessible core.
        int padding = 0;
        int rows = 0;
        while (line() != "Spline")
        {
            const auto v = parse(20, 20);
            if (rows == padding && std::ranges::all_of(v, [](double x) { return x == 1.; }))
            {
                ++padding;
            }
            else
            {
                for (int k : {0, 1, 2, 3, 4, 7, 10, 11, 12, 13, 14, 17})
                {
                    if (v[k] != 0.)
                        fail("d channels are unsupported");
                }
                if ((p.z_a == 1 || p.z_b == 1) && (v[5] != 0 || v[6] != 0 || v[15] != 0 || v[16] != 0))
                    fail("p-p channels require two p shells");
                if (p.z_a == 1 && p.z_b == 1 && (v[8] != 0 || v[18] != 0))
                    fail("H-H supports only s-s channels");
            }
            if (rows < p.n_grid)
                data.samples.push_back({v[9], v[8], v[5], v[6], v[19], v[18], v[15], v[16]});
            ++rows;
        }
        if (rows <= p.n_grid || rows - padding > p.n_grid + 1 || padding >= p.n_grid)
            fail("grid length does not match header");
        p.sk = data.samples.data();
    }

    void spline(PairData& data)
    {
        auto& p = data.table;
        const auto rep = numbers(2);
        p.n_rep_int = count(rep[0]);
        p.rep_cutoff = rep[1];
        const auto exp = numbers(3);
        p.rep_a1 = exp[0];
        p.rep_a2 = exp[1];
        p.rep_a3 = exp[2];
        double end = 0;
        for (int i = 0; i < p.n_rep_int; ++i)
        {
            const auto row = numbers(i + 1 == p.n_rep_int ? 8 : 6);
            if (row[0] < 0 || row[1] <= row[0] || (i && row[0] != end))
                fail("invalid repulsive spline interval");
            end = row[1];
            data.spline.insert(data.spline.end(), row.begin(), row.begin() + 8);
        }
        if (end != p.rep_cutoff)
            fail("spline does not end at the cutoff");
        p.rep_int = data.spline.data();
    }

    static const char* symbol(int z)
    {
        for (const auto& el : kDftb3obElements)
        {
            if (el.z == z)
                return el.sym;
        }
        throw std::invalid_argument("SKF: unsupported atomic number " + std::to_string(z));
    }

  private:
    using Row = std::array<double, 20>;
    std::string file_;
    std::ifstream input_;
    std::string buffer_;
    int number_ = 0;

    [[noreturn]] void fail(const char* why) const
    {
        throw std::invalid_argument(file_ + ":" + std::to_string(number_) + ": " + why);
    }
    int count(double n) const
    {
        if (n < 1 || n > std::numeric_limits<int>::max() || std::trunc(n) != n)
            fail("invalid grid or spline count");
        return static_cast<int>(n);
    }
    std::string_view line()
    {
        while (std::getline(input_, buffer_))
        {
            ++number_;
            const auto first = buffer_.find_first_not_of(" \t\r");
            if (first != std::string::npos)
                return std::string_view(buffer_).substr(first, buffer_.find_last_not_of(" \t\r") - first + 1);
        }
        fail("truncated grid or missing Spline data");
    }
    Row numbers(int width, int maximum = 0)
    {
        line();
        return parse(width, maximum ? maximum : width);
    }
    Row parse(int width, int maximum)
    {
        Row row{};
        int used = 0;
        for (char& c : buffer_)
        {
            if (c == 'D' || c == 'd')
                c = 'E';
        }
        std::string_view rest(buffer_);
        constexpr auto separators = " \t\r,";
        while (!rest.empty())
        {
            const auto first = rest.find_first_not_of(separators);
            // Whitespace can repeat. A comma needs a preceding value, even at the end of a row.
            if (std::ranges::count(rest.substr(0, first), ',') > (used == 0 ? 0 : 1))
                fail("empty numeric field");
            if (first == std::string_view::npos)
                break;
            rest.remove_prefix(first);
            auto token = rest.substr(0, rest.find_first_of(separators));
            rest.remove_prefix(token.size());
            int repeat = 1;
            const auto star = token.find('*');
            if (star != std::string_view::npos)
            {
                const auto prefix = token.substr(0, star);
                const auto result = std::from_chars(prefix.data(), prefix.data() + prefix.size(), repeat);
                if (result.ec != std::errc{} || result.ptr != prefix.data() + prefix.size() || repeat <= 0)
                    fail("invalid repeat count");
                token.remove_prefix(star + 1);
            }
            // from_chars accepts a leading minus but requires us to consume a leading plus.
            if (token.starts_with('+'))
            {
                token.remove_prefix(1);
                if (token.starts_with('-') || token.starts_with('+'))
                    fail("multiple signs in numeric field");
            }
            double value = 0.;
            const auto result = std::from_chars(token.data(), token.data() + token.size(), value);
            if (result.ec != std::errc{} || result.ptr != token.data() + token.size() || !std::isfinite(value))
                fail("expected a finite number in a simple SKF file");
            if (repeat > maximum - used)
                fail("too many columns");
            std::fill_n(row.begin() + used, repeat, value);
            used += repeat;
        }
        if (used < width)
            fail("too few columns");
        return row;
    }
};
} // namespace

struct SlaterKosterSet::Data
{
    std::array<basis_data::Dftb3obElement, 9> atoms{};
    std::array<std::array<PairData, 9>, 9> pairs;
};

SlaterKosterSet::SlaterKosterSet(const std::filesystem::path& directory)
{
    auto data = std::make_shared<Data>();
    bool found = false;
    for (const auto& a : basis_data::kDftb3obElements)
    {
        for (const auto& b : basis_data::kDftb3obElements)
        {
            const auto file = directory / (std::string(a.sym) + "-" + b.sym + ".skf");
            if (!std::filesystem::exists(file))
                continue;
            Skf(file).read(a.z, b.z, data->atoms[a.z], data->pairs[a.z][b.z]);
            found = true;
        }
    }
    if (!found)
        throw std::invalid_argument("SKF: supply a directory with H/C/N/O A-B.skf files");
    data_ = data;
    for (const auto& a : basis_data::kDftb3obElements)
    {
        for (const auto& b : basis_data::kDftb3obElements)
        {
            if (data->pairs[a.z][b.z].table.sk)
            {
                (void)element(a.z);
                (void)element(b.z);
            }
            if (!data->atoms[a.z].z || !data->atoms[b.z].z || a.z >= b.z)
                continue;
            const auto& forward = pair(a.z, b.z);
            const auto& reverse = pair(b.z, a.z);
            // Only sp is directional. Otherwise a permutation would change
            // the Hamiltonian or the repulsive energy.
            auto same = [](const auto& x, const auto& y) {
                return x.h_ss == y.h_ss && x.h_pps == y.h_pps && x.h_ppp == y.h_ppp && x.s_ss == y.s_ss &&
                       x.s_pps == y.s_pps && x.s_ppp == y.s_ppp;
            };
            const auto& ab = data->pairs[a.z][b.z];
            const auto& ba = data->pairs[b.z][a.z];
            if (forward.grid != reverse.grid || !std::ranges::equal(ab.samples, ba.samples, same) ||
                forward.rep_a1 != reverse.rep_a1 || forward.rep_a2 != reverse.rep_a2 ||
                forward.rep_a3 != reverse.rep_a3 || ab.spline != ba.spline)
            {
                throw std::invalid_argument(std::string("SKF: inconsistent reverse pair for ") + a.sym + "-" + b.sym +
                                            ".skf");
            }
        }
    }
}

const basis_data::Dftb3obElement& SlaterKosterSet::element(int z) const
{
    if (z <= 0 || z >= static_cast<int>(data_->atoms.size()) || !data_->atoms[z].z)
        throw std::invalid_argument("SKF: missing self pair for atomic number " + std::to_string(z));
    return data_->atoms[z];
}

const basis_data::Dftb3obPair& SlaterKosterSet::pair(int a, int b) const
{
    const auto& p = data_->pairs.at(a).at(b).table;
    if (!p.sk)
        throw std::invalid_argument(std::string("SKF: missing ") + Skf::symbol(a) + "-" + Skf::symbol(b) + ".skf");
    return p;
}
} // namespace ATV::cpu::semiempirical
