/// @file cpu/device/fft_buffer.h
/// @brief Aligned work array of a Fourier transform.
#pragma once

#include <cstddef>
#include <fftw3.h>
#include <new>
#include <utility>

namespace ATV::cpu::device
{

/// @brief Owns memory from `fftw_malloc`, aligned for the vector instructions
///        of the transforms.
/// @tparam T Element type (a real type or `fftw_complex`).
template <typename T>
class FftBuffer
{
    T* p_ = nullptr;
    std::size_t n_ = 0;

  public:
    FftBuffer() = default;
    /// @brief Allocate @p n elements, uninitialized.
    explicit FftBuffer(std::size_t n) { resize(n); }
    ~FftBuffer() { fftw_free(p_); }
    FftBuffer(const FftBuffer&) = delete;
    FftBuffer& operator=(const FftBuffer&) = delete;
    FftBuffer(FftBuffer&& other) noexcept : p_(std::exchange(other.p_, nullptr)), n_(std::exchange(other.n_, 0)) {}
    FftBuffer& operator=(FftBuffer&& other) noexcept
    {
        std::swap(p_, other.p_);
        std::swap(n_, other.n_);
        return *this;
    }

    /// @brief Hold @p n elements. The same size keeps the memory and its
    ///        contents, another size leaves the elements uninitialized.
    /// @throws std::bad_alloc without memory; the buffer is empty then.
    void resize(std::size_t n)
    {
        if (n == n_)
            return;
        fftw_free(p_);
        p_ = nullptr;
        n_ = 0;
        if (n == 0)
            return;
        p_ = static_cast<T*>(fftw_malloc(sizeof(T) * n));
        if (!p_)
            throw std::bad_alloc();
        n_ = n;
    }
    /// @brief First element, null when empty.
    T* data() { return p_; }
    /// @brief First element, null when empty.
    [[nodiscard]] const T* data() const { return p_; }
    /// @brief Number of elements.
    [[nodiscard]] std::size_t size() const { return n_; }
};

} // namespace ATV::cpu::device
