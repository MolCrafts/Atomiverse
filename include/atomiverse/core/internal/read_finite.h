/// @file core/internal/read_finite.h
/// @brief Reads one number of a table.
#pragma once

#include <cmath>
#include <cstdlib>
#include <istream>
#include <limits>
#include <string>

namespace ATV::detail
{

/// @brief Read the next finite number of a stream that can seek.
///
/// Tabulated functions decay below the normal range of a double, and libc++
/// fails a stream at such a number while libstdc++ reads it. Here it is read.
/// @return Whether @p value is a finite number; the stream has failed otherwise.
inline bool read_finite(std::istream& in, double& value)
{
    in >> std::ws;
    const auto start = in.tellg();
    if (in >> value)
    {
        if (std::isfinite(value))
            return true;
        in.setstate(std::ios::failbit);
        return false;
    }
    in.clear();
    std::string word;
    if (!in.seekg(start) || !(in >> word))
        return false;
    char* end = nullptr;
    value = std::strtod(word.c_str(), &end);
    const auto length = end - word.c_str();
    if (length != 0 && std::abs(value) < std::numeric_limits<double>::min())
    {
        // Stop behind the number, as extraction does.
        if (*end != '\0')
            in.seekg(start + static_cast<std::streamoff>(length));
        return true;
    }
    in.setstate(std::ios::failbit);
    return false;
}

} // namespace ATV::detail
