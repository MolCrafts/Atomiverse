/// @file cpu/planewave/internal/upf_reader.cpp
/// @brief Positional UPF v1 and attributed XML UPF reader.

#include "atomiverse/cpu/planewave/internal/upf_reader.h"
#include "atomiverse/cpu/planewave/internal/paw_data.h"
#include "atomiverse/cpu/planewave/paw_pseudopotential.h"
#include "atomiverse/molpy.hpp"
#include <algorithm>

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace ATV::cpu::pw::internal
{

namespace
{

std::string extract_attr(const std::string& line, const std::string& attr)
{
    // Match " attr=\"" (space-prefixed) to avoid matching substrings
    // like "l=\"" inside "label=\"3S\""
    std::string pat = " " + attr + "=\"";
    auto p = line.find(pat);
    if (p == std::string::npos)
        return "";
    p += pat.size(); // skip past ' attr="'
    auto q = line.find('\"', p);
    if (q == std::string::npos)
        return "";
    return line.substr(p, q - p);
}

std::string trim(const std::string& text)
{
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos)
        return {};
    return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

// Fortran/XML logical attribute; absent means false.
bool boolean_attribute(const std::string& line, const char* attribute)
{
    auto value = trim(extract_attr(line, attribute));
    for (char& c : value)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (value.empty() || value == "f" || value == "false" || value == ".false." || value == "0")
        return false;
    if (value == "t" || value == "true" || value == ".true." || value == "1")
        return true;
    throw std::invalid_argument(std::string("UPF: invalid logical attribute ") + attribute);
}

void require_false_attribute(const std::string& line, const char* attribute)
{
    if (boolean_attribute(line, attribute))
        throw std::invalid_argument(std::string("UPF: unsupported channel ") + attribute);
}

double number_attribute(const std::string& line, const char* attribute)
{
    const auto value = trim(extract_attr(line, attribute));
    std::size_t used = 0;
    double number = 0;
    try
    {
        number = std::stod(value, &used);
    }
    catch (const std::exception&)
    {
        throw std::invalid_argument(std::string("UPF: invalid numeric attribute ") + attribute);
    }
    if (used != value.size() || !std::isfinite(number))
        throw std::invalid_argument(std::string("UPF: invalid numeric attribute ") + attribute);
    return number;
}

int integral_attribute(const std::string& line, const char* attribute, bool required)
{
    if (!required && trim(extract_attr(line, attribute)).empty())
        return 0;
    const auto value = number_attribute(line, attribute);
    if (value != std::round(value) || value < std::numeric_limits<int>::min() ||
        value > std::numeric_limits<int>::max())
        throw std::invalid_argument(std::string("UPF: require integral attribute ") + attribute);
    return static_cast<int>(value);
}

int atomic_number(const std::string& symbol)
{
    // Reuse molpy' canonical periodic table rather than maintain a second
    // symbol-to-Z mapping. This conversion runs once when admitting the file.
    const auto name = trim(symbol);
    if (name.empty())
        throw std::invalid_argument("UPF: missing element identity");
    auto frame = molrs::frame_new();
    const std::vector<rust::String> symbols{rust::String(name)};
    try
    {
        molrs::frame_set_column_str(*frame, "atoms", "element", {symbols.data(), symbols.size()});
        molrs::frame_fill_atomic_numbers(*frame);
        return static_cast<int>(molrs::frame_column_u64(*frame, "atoms", "atomic_number")[0]);
    }
    catch (const std::exception&)
    {
        throw std::invalid_argument("UPF: invalid element identity " + name);
    }
}

bool tag_open(const std::string& line, const std::string& tag, bool include_empty = false)
{
    auto p = line.find("<" + tag);
    if (p == std::string::npos)
        return false;
    // Ensure exact tag match: next char must be '>', ' ', '\t', '.', or digit
    auto end = p + 1 + tag.size();
    if (end < line.size())
    {
        char c = line[end];
        if (c != '>' && c != '/' && c != ' ' && c != '\t' && c != '\r' && c != '\n' && c != '.' &&
            !std::isdigit(static_cast<unsigned char>(c)))
            return false;
    }
    return include_empty || line.find("/>") == std::string::npos;
}

bool tag_close(const std::string& line, const std::string& tag) { return line.find("</" + tag) != std::string::npos; }

void reject_unsupported(const std::string& line)
{
    if (line.find("<PP_") == std::string::npos)
        return;
    for (const char* tag : {"PP_ADDINFO", "PP_PAW", "PP_COULOMB", "PP_QIJ", "PP_QIJL", "PP_AUGMENTATION", "PP_SPIN_ORB",
                            "PP_Q", "PP_RELBETA", "PP_RELWFC"})
    {
        if (tag_open(line, tag, true))
            throw std::invalid_argument(std::string("UPF: unsupported ") + tag);
    }
}

// UPF v2 writers (ONCVPSP, pslibrary) put one attribute per line in the
// opening tag. Join lines until the '>' that ends the opening tag so
// attribute extraction sees the full tag and value parsing starts after
// it. Single-line tags pass through unchanged.
std::string join_open_tag(std::istream& in, std::string line)
{
    while (line.find('>') == std::string::npos)
    {
        std::string next;
        if (!std::getline(in, next))
            throw std::invalid_argument("UPF: truncated opening tag");
        if (next.find('<') != std::string::npos)
            throw std::invalid_argument("UPF: malformed opening tag");
        line += ' ';
        line += next;
    }
    return line;
}

std::vector<AccReal> parse_values(std::istream& in, const std::string& end_tag)
{
    std::vector<AccReal> vals;
    std::string line;
    while (std::getline(in, line))
    {
        reject_unsupported(line);
        if (tag_close(line, end_tag))
            return vals;
        // strtod keeps the subnormal tails of the tables. Extraction from a stream refuses them with libc++.
        constexpr const char* blank = " \t\r";
        const char* at = line.c_str();
        while (*(at += std::strspn(at, blank)) != '\0')
        {
            char* end = nullptr;
            const double d = std::strtod(at, &end);
            if (end == at || !std::isfinite(d))
                throw std::invalid_argument("UPF: invalid numeric sample in " + end_tag);
            vals.push_back(static_cast<AccReal>(d));
            at = end;
        }
    }
    throw std::invalid_argument("UPF: missing closing tag for " + end_tag);
}

class PositionalReader
{
    std::istream& input;
    std::string line;

    static void require(bool valid)
    {
        if (!valid)
            throw std::invalid_argument("UPF: invalid positional record");
    }

    std::string_view record()
    {
        while (std::getline(input, line))
        {
            const auto start = line.find_first_not_of(" \t\r");
            if (start != std::string::npos)
            {
                require(line.find('<', start + 1) == std::string::npos);
                return std::string_view(line).substr(start, line.find_last_not_of(" \t\r") - start + 1);
            }
        }
        throw std::invalid_argument("UPF: truncated positional section");
    }

    static std::string_view token(std::string_view& row)
    {
        require(!row.empty());
        const auto end = row.find_first_of(" \t");
        const auto value = row.substr(0, end);
        const auto next = row.find_first_not_of(" \t", end);
        row = next == std::string_view::npos ? std::string_view{} : row.substr(next);
        require(value.front() != '<');
        return value;
    }

    template <typename Number>
    static Number number(std::string_view& row)
    {
        auto value = token(row);
        if (value.front() == '+')
        {
            value.remove_prefix(1);
            require(!value.empty() && value.front() != '-');
        }
        std::string normalized;
        const auto exponent = value.find_first_of("dD");
        if (exponent != std::string_view::npos)
        {
            normalized = value;
            normalized[exponent] = 'E';
            value = normalized;
        }
        Number result{};
        const char* const begin = value.data();
        const char* const end = begin + value.size();
        const auto parsed = std::from_chars(begin, end, result);
        require(parsed.ec == std::errc{} && parsed.ptr == end && std::isfinite(result));
        return result;
    }

    template <typename Number>
    Number scalar()
    {
        auto row = record();
        return number<Number>(row);
    }

    std::vector<AccReal> samples(int count)
    {
        std::vector<AccReal> values(count);
        auto dest = values.begin();
        while (dest != values.end())
        {
            auto row = record();
            while (!row.empty())
            {
                require(dest != values.end());
                *dest++ = number<AccReal>(row);
            }
        }
        return values;
    }

    void nonlocal(NcPotentialData& data, int count, int mesh)
    {
        require(record() == "<PP_NONLOCAL>");
        for (int index = 0; index < count; ++index)
        {
            require(record() == "<PP_BETA>");
            auto row = record();
            require(number<int>(row) == index + 1);
            const int angular = number<int>(row);
            const int support = scalar<int>();
            require(support >= 3 && support <= mesh);
            data.kb.push_back({angular, samples(support), static_cast<std::size_t>(support)});
            row = record();
            if (row != "</PP_BETA>")
            {
                number<AccReal>(row);
                if (!row.empty())
                    number<AccReal>(row);
                require(row.empty());
                row = record();
                if (row != "</PP_BETA>")
                {
                    token(row);
                    require(row.empty());
                    row = record();
                }
            }
            require(row == "</PP_BETA>");
        }
        if (count)
        {
            require(record() == "<PP_DIJ>");
            const int entries = scalar<int>();
            require(entries >= 0 && entries <= count * (count + 1LL) / 2);
            data.d_ij.resize(static_cast<std::size_t>(count) * count);
            std::vector<bool> seen(data.d_ij.size());
            for (int entry = 0; entry < entries; ++entry)
            {
                auto row = record();
                const int left = number<int>(row);
                const int right = number<int>(row);
                require(left >= 1 && left <= count && right >= 1 && right <= count);
                const int direct = (left - 1) * count + right - 1;
                const int reverse = (right - 1) * count + left - 1;
                require(!seen[direct]);
                seen[direct] = seen[reverse] = true;
                data.d_ij[direct] = data.d_ij[reverse] = number<AccReal>(row);
                require(row.empty());
            }
            require(record() == "</PP_DIJ>");
        }
        require(record() == "</PP_NONLOCAL>");
    }

  public:
    explicit PositionalReader(std::istream& stream) : input(stream) {}

    void read(NcPotentialData& data, std::uintmax_t bytes)
    {
        const int version = scalar<int>();
        require(version == 0 || version == 1);
        auto row = record();
        data.atomic_number = atomic_number(std::string(token(row)));
        row = record();
        require(token(row) == "NC");
        // Core-corrected (PP_NLCC) positional files are not admitted; the
        // XML reader carries NLCC.
        row = record();
        const auto core = token(row);
        require(core == "F" || core == "f" || core == ".FALSE." || core == ".false.");
        // The functional record is not interpreted: as for XML UPF, the
        // XC functional is the method's (PWMethod::xc), never the file's.
        row = record();
        require(row.find('<') == std::string_view::npos);
        const auto valence = scalar<double>();
        require(valence >= 1 && valence <= data.atomic_number && valence == std::round(valence));
        data.z_val = static_cast<int>(valence);
        scalar<AccReal>();
        row = record();
        number<AccReal>(row);
        number<AccReal>(row);
        data.l_max = scalar<int>();
        const int mesh = scalar<int>();
        // A v1 file always holds four mesh-length arrays (PP_R, PP_RAB,
        // PP_LOCAL, PP_RHOATOM) of at least a digit and a separator per value,
        // so a mesh above bytes / 8 cannot fit; reject it before it sizes any
        // allocation.
        require(mesh >= 3 && static_cast<std::uintmax_t>(mesh) <= bytes / 8);
        row = record();
        data.nwfc = number<int>(row);
        const int count = number<int>(row);
        require(data.nwfc >= 0 && count >= 0 && count * 1LL * count <= std::numeric_limits<int>::max());
        row = record();
        require(row.find('<') == std::string_view::npos);
        for (int index = 0; index < data.nwfc; ++index)
        {
            row = record();
            token(row);
            data.lchi.push_back(number<int>(row));
            data.oc.push_back(number<AccReal>(row));
            require(row.empty());
        }
        require(record() == "</PP_HEADER>");
        require(record() == "<PP_MESH>");
        require(record() == "<PP_R>");
        data.r = samples(mesh);
        require(record() == "</PP_R>");
        require(record() == "<PP_RAB>");
        data.rab = samples(mesh);
        require(record() == "</PP_RAB>");
        require(record() == "</PP_MESH>");
        require(record() == "<PP_LOCAL>");
        data.v_loc = samples(mesh);
        require(record() == "</PP_LOCAL>");
        nonlocal(data, count, mesh);
        require(record() == "<PP_PSWFC>");
        for (int index = 0; index < data.nwfc; ++index)
        {
            row = record();
            require(row.find('<') == std::string_view::npos);
            data.chi.push_back(samples(mesh));
        }
        require(record() == "</PP_PSWFC>");
        require(record() == "<PP_RHOATOM>");
        data.rho_atom = samples(mesh);
        require(record() == "</PP_RHOATOM>");
        input >> std::ws;
        require(input.eof());
    }
};

// Drop the free text of PP_INFO; keep what follows on its last line.
void skip_info(std::istream& f, std::string& line)
{
    if (trim(line) == "<PP_INFO/>")
    {
        line.clear();
        return;
    }
    while (line.find("</PP_INFO>") == std::string::npos)
    {
        if (!std::getline(f, line))
            throw std::invalid_argument("UPF: unterminated PP_INFO");
    }
    line.erase(0, line.find("</PP_INFO>") + std::strlen("</PP_INFO>"));
}

// Admission fixes the chemical identity and representation before reading
// radial tables; a scalar NC operator cannot emulate spin-orbit, ultrasoft or
// PAW physics.
// @return Whether the header declares a core correction.
bool read_header(const std::string& line, NcPotentialData& upf, bool paw = false)
{
    if (paw)
    {
        auto functional = trim(extract_attr(line, "functional"));
        std::erase(functional, ' ');
        if (trim(extract_attr(line, "pseudo_type")) != "PAW" || !boolean_attribute(line, "is_paw") ||
            (functional != "SLAPWPBXPBC" && functional != "PBE"))
            throw std::invalid_argument("UPF: expected a scalar PBE PAW potential");
        require_false_attribute(line, "has_so");
        require_false_attribute(line, "is_coulomb");
    }
    else
    {
        if (trim(extract_attr(line, "pseudo_type")) != "NC")
            throw std::invalid_argument("UPF: require an explicitly declared scalar NC potential");
        for (const char* flag : {"is_ultrasoft", "is_paw", "has_so", "is_coulomb"})
            require_false_attribute(line, flag);
    }
    const bool core_correction = boolean_attribute(line, "core_correction");
    const auto relativistic = trim(extract_attr(line, "relativistic"));
    if (!relativistic.empty() && relativistic != "no" && relativistic != "scalar")
        throw std::invalid_argument("UPF: spin-orbit relativistic potential is unsupported");
    upf.atomic_number = atomic_number(extract_attr(line, "element"));
    upf.z_val = integral_attribute(line, "z_valence", true);
    upf.l_max = integral_attribute(line, "l_max", false);
    return core_correction;
}

void read_mesh(std::istream& f, std::string& line, NcPotentialData& upf)
{
    while (std::getline(f, line))
    {
        reject_unsupported(line);
        if (tag_open(line, "PP_R"))
        {
            line = join_open_tag(f, line);
            upf.r = parse_values(f, "PP_R");
        }
        else if (tag_open(line, "PP_RAB"))
        {
            line = join_open_tag(f, line);
            upf.rab = parse_values(f, "PP_RAB");
        }
        if (tag_close(line, "PP_MESH"))
            break;
    }
}

// Physical core density on the radial mesh [e/Bohr^3], admitted only when the
// header declares it.
void read_core_density(std::istream& f, const std::string& line, bool core_correction, NcPotentialData& upf)
{
    if (!core_correction || !upf.rho_core.empty() || line.find("/>") != std::string::npos)
        throw std::invalid_argument("UPF: PP_NLCC without core_correction, empty or repeated");
    upf.rho_core = parse_values(f, "PP_NLCC");
    if (!trim(extract_attr(line, "size")).empty() &&
        integral_attribute(line, "size", true) != static_cast<int>(upf.rho_core.size()))
        throw std::invalid_argument("UPF: PP_NLCC size mismatch");
}

NcPotentialData::KBProjector read_projector(std::istream& f, const std::string& line, bool paw = false)
{
    const int l = integral_attribute(line, "angular_momentum", true);
    NcPotentialData::KBProjector kb;
    kb.l = l;
    kb.beta = parse_values(f, "PP_BETA");
    const auto cutoff = trim(extract_attr(line, "cutoff_radius_index"));
    const int cutoff_points = cutoff.empty() ? 0 : integral_attribute(line, "cutoff_radius_index", true);
    if (!cutoff.empty() && cutoff_points < 3)
    {
        throw std::invalid_argument("UPF: projector cutoff must be an integral index "
                                    ">= 3");
    }
    // No compact domain declaration means the supplied table
    // itself declares the full integration domain.
    kb.radial_points = cutoff.empty() ? kb.beta.size() : static_cast<std::size_t>(cutoff_points);
    if (kb.radial_points < 3 || kb.radial_points > kb.beta.size())
    {
        throw std::invalid_argument("UPF: PP_BETA cutoff_radius_index must describe at "
                                    "least three supplied samples");
    }
    if (!paw)
        kb.beta.resize(kb.radial_points);
    return kb;
}

void validate_channels(const NcPotentialData& upf, const PawData& paw)
{
    const auto n = upf.kb.size();
    std::size_t expected = 0;
    for (int j = 0; j < upf.n_proj(); ++j)
    {
        for (int i = 0; i <= j; ++i)
        {
            const int a = upf.kb[i].l;
            const int b = upf.kb[j].l;
            if (a < 0 || a > 3 || b < 0 || b > 3)
            {
                throw std::invalid_argument("UPF: invalid PAW beta l");
            }
            for (int l = std::abs(a - b); l <= a + b; l += 2)
            {
                ++expected;
                if (!paw.augmentation.contains({i, j, l}))
                {
                    throw std::invalid_argument("UPF: missing PAW pair channel");
                }
            }
        }
    }
    if (paw.overlap.size() != n * n || paw.augmentation.size() != expected)
    {
        throw std::invalid_argument("UPF: inconsistent PAW overlap or angular selection");
    }
}
void read_augmentation(std::istream& f, const std::string& header, const NcPotentialData& upf, PawData& paw)
{
    const auto n = upf.kb.size();
    const int limit = integral_attribute(header, "l_max_aug", true);
    const auto epsilon = number_attribute(header, "augmentation_epsilon");
    const int points = integral_attribute(header, "cutoff_r_index", true);
    if (paw.augmentation_points || !boolean_attribute(header, "q_with_l") ||
        integral_attribute(header, "nqf", false) != 0 || limit != 2 * upf.l_max || limit < 0 || limit > 6 ||
        integral_attribute(header, "nqlc", true) != limit + 1 || epsilon < 0 || points < 3 ||
        static_cast<std::size_t>(points) > upf.r.size() || !n)
    {
        throw std::invalid_argument("UPF: require a single resolved PAW augmentation on the radial mesh");
    }
    paw.augmentation_points = points;
    std::string line;
    while (std::getline(f, line))
    {
        if (tag_close(line, "PP_AUGMENTATION"))
        {
            break;
        }
        if (line.find("<!--") != std::string::npos)
        {
            while (line.find("-->") == std::string::npos)
            {
                if (!std::getline(f, line))
                {
                    throw std::invalid_argument("UPF: truncated comment");
                }
            }
            continue;
        }
        if (tag_open(line, "PP_Q") && paw.overlap.empty())
        {
            paw.overlap = parse_values(f, "PP_Q");
        }
        else if (tag_open(line, "PP_MULTIPOLES") && paw.multipoles.empty())
        {
            paw.multipoles = parse_values(f, "PP_MULTIPOLES");
        }
        else if (tag_open(line, "PP_QIJL", true))
        {
            line = join_open_tag(f, line);
            const int first = integral_attribute(line, "first_index", true);
            const int last = integral_attribute(line, "second_index", true);
            const int l = integral_attribute(line, "angular_momentum", true);
            if (first < 1 || last < first || static_cast<std::size_t>(last) > n || l < 0 || l > limit ||
                integral_attribute(line, "composite_index", true) !=
                    first + static_cast<long long>(last) * (last - 1) / 2 ||
                paw.multipoles.size() != n * n * (limit + 1))
            {
                throw std::invalid_argument("UPF: PAW pair or multipole index mismatch");
            }
            const int i = first - 1;
            const int j = last - 1;
            auto values = line.find("/>") == std::string::npos ? parse_values(f, "PP_QIJL") : std::vector<double>{};
            if (std::abs(paw.multipoles[(l * n + j) * n + i]) < epsilon)
            {
                values.assign(upf.r.size(), 0);
            }
            if (values.size() != upf.r.size() ||
                !paw.augmentation.emplace(std::tuple{i, j, l}, std::move(values)).second)
            {
                throw std::invalid_argument("UPF: duplicate or invalid PAW augmentation channel");
            }
        }
        else if (!trim(line).empty())
        {
            throw std::invalid_argument("UPF: unsupported PAW augmentation data");
        }
    }
    validate_channels(upf, paw);
}

void read_nonlocal(std::istream& f, std::string& line, NcPotentialData& upf, PawData* paw = nullptr)
{
    while (std::getline(f, line))
    {
        if (paw && tag_open(line, "PP_AUGMENTATION"))
        {
            read_augmentation(f, join_open_tag(f, line), upf, *paw);
            continue;
        }
        reject_unsupported(line);
        if (tag_close(line, "PP_NONLOCAL"))
        {
            break;
        }
        // Read PP_BETA sections
        if (tag_open(line, "PP_BETA"))
        {
            line = join_open_tag(f, line);
            if (paw && integral_attribute(line, "index", true) != upf.n_proj() + 1)
            {
                throw std::invalid_argument("UPF: invalid PAW projector order");
            }
            upf.kb.push_back(read_projector(f, line, paw != nullptr));
        }
        // Read PP_DIJ (after all betas) — full matrix
        if (tag_open(line, "PP_DIJ"))
        {
            upf.d_ij = parse_values(f, "PP_DIJ");
        }
        // Read PP_RHOATOM (may appear inside or outside PP_NONLOCAL)
        if (tag_open(line, "PP_RHOATOM"))
        {
            upf.rho_atom = parse_values(f, "PP_RHOATOM");
        }
    }
}

struct PawHeader
{
    int mesh = 0;
    int projectors = 0;
    int guesses = 0;
    bool full = false;
    bool onsite = false;
};
void read_paw_dimensions(const std::string& line, int l_max, PawHeader& header)
{
    header.mesh = integral_attribute(line, "mesh_size", true);
    header.projectors = integral_attribute(line, "number_of_proj", true);
    header.guesses = integral_attribute(line, "number_of_wfc", true);
    if (l_max < 0 || l_max > 3 || integral_attribute(line, "l_max_rho", true) != 2 * l_max)
        throw std::invalid_argument("UPF: invalid PAW angular limits");
}
bool read_paw_section(std::istream& f, std::string& line, const NcPotentialData& upf, PawData& paw, PawHeader& header)
{

    if (tag_open(line, "UPF", true) && !extract_attr(line, "version").starts_with("2."))
    {
        throw std::invalid_argument("PAW requires UPF v2");
    }
    if (tag_open(line, "PP_FULL_WFC"))
    {
        if (header.full || integral_attribute(join_open_tag(f, line), "number_of_wfc", true) != header.projectors)
        {
            throw std::invalid_argument("UPF: invalid PAW partial wave count");
        }
        header.full = true;
    }
    if (tag_open(line, "PP_AEWFC") || line.find("<PP_PSWFC.") != std::string::npos)
    {
        line = join_open_tag(f, line);
        const bool ae = tag_open(line, "PP_AEWFC");
        auto& waves = ae ? paw.ae : paw.ps;
        if (!header.full || waves.size() >= upf.kb.size() ||
            integral_attribute(line, "index", true) != static_cast<int>(waves.size() + 1) ||
            integral_attribute(line, "l", true) != upf.kb[waves.size()].l)
        {
            throw std::invalid_argument("UPF: invalid PAW partial wave order");
        }
        waves.push_back(parse_values(f, ae ? "PP_AEWFC" : "PP_PSWFC"));
        if (waves.back().size() != upf.r.size())
        {
            throw std::invalid_argument("UPF: short PAW partial wave");
        }
        return true;
    }
    if (tag_open(line, "PP_PAW"))
    {
        if (header.onsite || integral_attribute(join_open_tag(f, line), "paw_data_format", true) != 2)
        {
            throw std::invalid_argument("UPF: expected PAW format 2");
        }
        header.onsite = true;
        return true;
    }
    if (tag_open(line, "PP_OCCUPATIONS"))
    {
        if (!header.onsite || !paw.occupations.empty())
        {
            throw std::invalid_argument("UPF: misplaced PAW occupations");
        }
        paw.occupations = parse_values(f, "PP_OCCUPATIONS");
    }
    if (tag_open(line, "PP_AE_NLCC"))
    {
        if (!header.onsite || !paw.core.empty())
        {
            throw std::invalid_argument("UPF: misplaced PAW core");
        }
        paw.core = parse_values(f, "PP_AE_NLCC");
    }

    return false;
}
void finish_paw(NcPotentialData& upf, std::shared_ptr<PawData> paw, const PawHeader& header, bool xml_root)
{

    if (!xml_root || !header.onsite || header.mesh < 3 || header.mesh % 2 == 0 ||
        header.mesh != static_cast<int>(upf.r.size()) || !paw->augmentation_points ||
        header.projectors != upf.n_proj() || header.guesses != upf.nwfc || paw->ae.size() != upf.kb.size() ||
        paw->ps.size() != upf.kb.size() || paw->occupations.size() != upf.kb.size() ||
        paw->core.size() != upf.r.size() || !(upf.r.front() > 0))
    {
        throw std::invalid_argument("UPF: incomplete PAW dataset");
    }
    const double dx = upf.rab.front() / upf.r.front();
    for (int i = 0; i < header.mesh; ++i)
    {
        if (std::abs(upf.rab[i] / upf.r[i] - dx) > 1e-10 ||
            (i && std::abs(std::log(upf.r[i] / upf.r[i - 1]) - dx) > 1e-10))
        {
            throw std::invalid_argument("UPF: PAW requires a logarithmic mesh");
        }
    }
    std::size_t support = paw->augmentation_points;
    for (const auto& beta : upf.kb)
    {
        support = std::max(support, beta.radial_points);
    }
    for (auto& beta : upf.kb)
    {
        if (beta.beta.size() < support)
        {
            throw std::invalid_argument("UPF: incomplete PAW beta support");
        }
        beta.radial_points = support;
    }
    upf.paw = std::move(paw);
}

NcPotentialData read_upf(const std::string& path, std::shared_ptr<PawData> paw)
{
    std::ifstream f(path);
    if (!f)
        throw std::runtime_error("UPF: cannot open " + path);

    NcPotentialData upf;
    PawHeader header;
    bool header_seen = false;
    bool xml_root = false;
    bool core_correction = false;
    std::string line;

    while (std::getline(f, line))
    {
        if (tag_open(line, "PP_INFO", true))
        {
            skip_info(f, line);
            if (trim(line).empty())
                continue;
        }
        if (paw && read_paw_section(f, line, upf, *paw, header))
            continue;
        reject_unsupported(line);
        if (tag_open(line, "UPF", true))
            xml_root = true;
        if (!header_seen && line.find("<PP_") != std::string::npos && line.find("<PP_HEADER") == std::string::npos)
            throw std::invalid_argument("UPF: section before header");
        if (line.find("<PP_HEADER") != std::string::npos)
        {
            if (header_seen)
                throw std::invalid_argument("UPF: duplicate header");
            if (trim(line) == "<PP_HEADER>")
            {
                if (xml_root || paw)
                    throw std::invalid_argument("UPF: missing XML attributes");
                PositionalReader(f).read(upf, std::filesystem::file_size(path));
                header_seen = true;
                break;
            }
            line = join_open_tag(f, line);
            core_correction = read_header(line, upf, paw != nullptr);
            if (paw)
            {
                read_paw_dimensions(line, upf.l_max, header);
            }
            header_seen = true;
        }
        if (tag_open(line, "PP_MESH"))
        {
            read_mesh(f, line, upf);
        }
        if (tag_open(line, "PP_NLCC", true))
        {
            read_core_density(f, join_open_tag(f, line), core_correction, upf);
        }
        if (tag_open(line, "PP_LOCAL"))
        {
            upf.v_loc = parse_values(f, "PP_LOCAL");
        }
        // PP_RHOATOM (atomic pseudocharge — used as initial density guess)
        if (tag_open(line, "PP_RHOATOM"))
        {
            upf.rho_atom = parse_values(f, "PP_RHOATOM");
        }
        if (tag_open(line, "PP_NONLOCAL"))
        {
            read_nonlocal(f, line, upf, paw.get());
        }

        // PP_CHI (atomic wavefunctions, top-level outside PP_NONLOCAL)
        if (tag_open(line, "PP_CHI"))
        {
            line = join_open_tag(f, line);
            const int l_chi = integral_attribute(line, "l", true);
            const auto occ = static_cast<AccReal>(number_attribute(line, "occupation"));
            auto chi_vals = parse_values(f, "PP_CHI");
            upf.chi.push_back(std::move(chi_vals));
            upf.lchi.push_back(l_chi);
            upf.oc.push_back(occ);
            ++upf.nwfc;
        }
    }

    if (!header_seen)
        throw std::invalid_argument("UPF: missing NC header in " + path);
    if (core_correction && upf.rho_core.empty())
        throw std::invalid_argument("UPF: core_correction without PP_NLCC");
    // Atomic-unit canonical data begin here. The numerical operators never
    // know the file's Rydberg convention.
    for (auto& value : upf.v_loc)
        value *= static_cast<AccReal>(0.5);
    for (auto& value : upf.d_ij)
        value *= static_cast<AccReal>(0.5);
    upf.validate();
    if (paw)
        finish_paw(upf, std::move(paw), header, xml_root);
    return upf;
}
} // namespace

NcPotentialData read_upf_v1(const std::string& path) { return read_upf(path, nullptr); }
NcPotentialData read_paw_upf(const std::string& path) { return read_upf(path, std::make_shared<PawData>()); }

} // namespace ATV::cpu::pw::internal

namespace ATV::cpu::pw
{
PawPseudopotential::PawPseudopotential(const std::string& path)
    : data_(std::make_shared<const internal::NcPotentialData>(internal::read_paw_upf(path)))
{
}
int PawPseudopotential::atomic_number() const { return data_->atomic_number; }
int PawPseudopotential::valence() const { return data_->z_val; }
} // namespace ATV::cpu::pw
