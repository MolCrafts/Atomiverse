/// @file tests/support/reference.h
/// @brief Reads the large reference values of the unit tests.
///
/// Values that other programs printed are constants in the test. A table too
/// large for source text is a file `tests/data/reference/<name>.npy`: one flat
/// float64 array, read here in order. A record has a member
/// `void read(Reference& in) { in(name, n, values); }` that lists its fields;
/// texts and vectors store their length first, matrices their two dimensions.
#pragma once
#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include <xtensor/containers/xarray.hpp>
#include <xtensor/io/xnpy.hpp>

namespace atv_test
{

class Reference
{
  public:
    explicit Reference(const std::string& name)
        : values_(xt::load_npy<double>(
              (std::filesystem::path(__FILE__).parent_path().parent_path() / "data/reference" / (name + ".npy"))
                  .string()))
    {
    }

    template <class... Fields>
    void operator()(Fields&... fields)
    {
        (field(fields), ...);
    }

    /// One value that is the whole file.
    template <class T>
    static T load(const std::string& name)
    {
        Reference in(name);
        T value{};
        in(value);
        if (in.at_ != in.values_.size())
            throw std::runtime_error("unread values in reference " + name);
        return value;
    }

  private:
    const double* take(std::size_t n)
    {
        if (n > values_.size() - at_)
            throw std::runtime_error("reference file too short");
        at_ += n;
        return values_.data() + at_ - n;
    }
    std::size_t count() { return static_cast<std::size_t>(*take(1)); }

    template <class T>
    void field(T& x)
    {
        if constexpr (std::is_arithmetic_v<T>)
        {
            x = static_cast<T>(*take(1));
        }
        else if constexpr (std::is_same_v<T, std::string>)
        {
            x.resize(count());
            std::copy_n(take(x.size()), x.size(), x.begin());
        }
        else if constexpr (requires { x.read(*this); })
        {
            x.read(*this);
        }
        else if constexpr (requires { x.shape(1); })
        {
            const std::size_t rows = count();
            const std::size_t cols = count();
            x.resize({rows, cols});
            std::copy_n(take(rows * cols), rows * cols, x.data());
        }
        else
        {
            if constexpr (requires { x.resize(1); })
                x.resize(count());
            for (auto& element : x)
                field(element);
        }
    }

    xt::xarray<double> values_;
    std::size_t at_ = 0;
};

} // namespace atv_test
