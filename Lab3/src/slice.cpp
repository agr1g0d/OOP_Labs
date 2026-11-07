#include <stdexcept>
#include "slice.h"
#include "exc.h"

namespace ds
{

template<class T>
MatrixSlice<T>::MatrixSlice(T* data, std::size_t size,
        std::size_t stride, SliceAxis axis)
    : data_(data), size_(size), stride_(stride), axis_(axis)
{
    if (stride == 0)
        throw std::invalid_argument("Invalid slice constructor call");
    if (size==0)
        data_ = nullptr;
}

template<class T>
std::size_t MatrixSlice<T>::size() const noexcept
{
    return size_;
}
template<class T>
bool MatrixSlice<T>::empty() const noexcept
{
    return size_ == 0;
}
template<class T>
std::size_t MatrixSlice<T>::stride() const noexcept
{
    return stride_;
}
template<class T>
SliceAxis MatrixSlice<T>::axis() const noexcept
{
    return axis_;
}
template<class T>
bool MatrixSlice<T>::is_continuous() const noexcept
{
    return stride_ == 1 || size_ < 2;
}
template<class T>
T* MatrixSlice<T>::data() const noexcept
{
    return data_;
}

template<class T>
T& MatrixSlice<T>::operator()(std::size_t index) const noexcept
{
    return data_[index * stride_];
}
template<class T>
T& MatrixSlice<T>::at(std::size_t index) const
{
    if (!data_) 
        throw exc::invalid_slice_usage("Slice is empty");
    if (index >= size_)
        throw exc::out_of_slice("Out of matrix slice range.");
    return data_[index * stride_];
}
template<class T>
std::span<T> MatrixSlice<T>::operator*() const
{
    if (!is_continuous())
        throw exc::invalid_slice_usage("Cannot return as span.");
    return std::span<T>(data_, size_);
}

template<class T>
std::span<T> MatrixSlice<T>::as_span() const
{
    if (!is_continuous())
        throw exc::invalid_slice_usage("Cannot return as span.");
    if (!size_)
        return std::span<T>();
    return std::span<T>(data_, size_);
} // та же проверка, что у operator*

template<class T>
MatrixSlice<const double> MatrixSlice<T>::as_const() const noexcept
{
    return MatrixSlice<const double>(data_, size_, stride_, axis_);
}

}
template class ds::MatrixSlice<double>;
template class ds::MatrixSlice<const double>;
