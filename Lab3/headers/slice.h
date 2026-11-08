#pragma once

#include <cstddef>
#include <span>

namespace ds
{

enum class SliceAxis { Row, Column };

template<class T>
class MatrixSlice
{
public:
    MatrixSlice() noexcept = default;
    MatrixSlice(T* data, std::size_t size,
                std::size_t stride, SliceAxis axis);

    std::size_t size() const noexcept;
    bool empty() const noexcept;
    std::size_t stride() const noexcept;
    SliceAxis axis() const noexcept;
    bool is_continuous() const noexcept;
    T* data() const noexcept;

    T& operator()(std::size_t index) const noexcept;
    T& at(std::size_t index) const;
    std::span<T> operator*() const;
    std::span<T> as_span() const; // та же проверка, что у operator*

    MatrixSlice<const double> as_const() const noexcept;

private:
    T* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t stride_ = 1;
    SliceAxis axis_ = SliceAxis::Row;  
};

}
