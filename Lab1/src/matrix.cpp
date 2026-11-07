#include <fstream>
#include <limits>
#include "matrix.h"
#include "dataset.h"
#include "exc.h"

namespace ds
{


void Matrix::check_bounds(std::size_t i, std::size_t j) const
{
    if (i < 0 || i >= n_rows || j < 0 || j >= n_cols) 
        throw exc::out_of_matrix("out of matrix bounds.");
}

Matrix::Matrix(std::size_t n_rows, std::size_t n_cols, 
        std::vector<std::string> features, 
        std::vector<double> data, 
        Layout layout)
    : n_rows(n_rows), n_cols(n_cols), features(features), 
        data(data), layout(layout) 
{
    if (n_rows*n_cols != data.size())
        return;
    if (n_cols != features.size())
        return;
    throw std::invalid_argument("Bad matrix constructor call.");
}


Matrix::Matrix(std::vector<EncodedColumn> encoded_data, std::size_t rows)
    : n_rows(rows), n_cols(encoded_data.size()),
        features(std::vector<std::string>(encoded_data.size())),
        data(std::vector<double>(encoded_data.size() * rows)),
        layout(Layout::RowMajor)
{
    for (int j = 0; j < n_cols; ++j)
    {
        features[j] = encoded_data[j].name;
        for (int i = 0; i < n_rows; ++i)
            data[i*n_cols + j] = encoded_data[j].values[i];
    }
}

Matrix::Matrix(const std::string& path)
{
    load(path);
}

void Matrix::load(const std::string& path)
{
    data.clear();
    features.clear();
    n_cols = n_rows = 0;

    std::ifstream in(path, std::ios::in | std::ios::binary);
    if (!in) throw std::runtime_error("binary input file not found.");

    layout = Layout::RowMajor;

    in.read(reinterpret_cast<char*>(&n_rows), sizeof(std::size_t));
    in.read(reinterpret_cast<char*>(&n_cols), sizeof(std::size_t));
    if (in.fail())
        throw std::runtime_error("binary reading error.");
    if (n_cols != 0 &&
        n_rows > std::numeric_limits<std::size_t>::max() / n_cols)
        throw std::runtime_error("binary matrix dimensions are too large.");
    features.resize(n_cols);
    data.resize(n_rows * n_cols);
    for (auto& name : features)
    {
        std::size_t len;
        in.read(reinterpret_cast<char*>(&len), sizeof(std::size_t));
        if (in.fail())
            throw std::runtime_error("binary reading error.");
        name.resize(len);
        in.read(name.data(), len);
        if (in.fail())
            throw std::runtime_error("binary reading error.");
    }
    in.read(reinterpret_cast<char*>(data.data()), n_rows*n_cols*sizeof(double));
    if (in.fail()) throw std::runtime_error("binary reading error.");
}

std::span<const double> Matrix::operator[](std::size_t i) const
{  
    if (layout == Layout::ColMajor) 
        throw exc::invalid_axis_access("Cannot return row as span.");
    return std::span<const double>(data.data() + i*n_cols, n_cols); 
}
std::span<double> Matrix::operator[](std::size_t i)
{
    if (layout == Layout::ColMajor)  
        throw exc::invalid_axis_access("Cannot return row as span.");
    return std::span<double>(data.data() + i*n_cols, n_cols); 
}

const double& Matrix::at(std::size_t i, std::size_t j) const
{
    check_bounds(i,j);
    switch (layout)
    {
        case Layout::RowMajor:
            return data[i*n_cols + j];
        case Layout::ColMajor:
            return data[i + n_rows*j];
        default:
            throw std::invalid_argument("unsupported layout");
    }
}
double& Matrix::at(std::size_t i, std::size_t j)
{
    check_bounds(i,j);
    switch (layout)
    {
        case Layout::RowMajor:
            return data[i*n_cols + j];
        case Layout::ColMajor:
            return data[i + n_rows*j];
        default:
            throw std::invalid_argument("unsupported layout");
    }
}

double& Matrix::operator()(std::size_t row, std::size_t col) & noexcept
{
    if  (layout == Layout::RowMajor)
        return data[row * n_cols + col];
    else
        return data[row + n_rows * col];
}
const double& Matrix::operator()(std::size_t row, std::size_t col) const & noexcept
{
    if  (layout == Layout::RowMajor)
        return data[row * n_cols + col];
    else
        return data[row + n_rows * col];
}

MatrixSlice<double> Matrix::operator()(std::size_t row, std::nullopt_t) & noexcept
{
    check_bounds(row,0);
    std::size_t stride = 
        layout==Layout::RowMajor ? 1:n_rows;
    double* p = 
        layout==Layout::RowMajor
        ? data.data() + n_cols*row
        : data.data() + row;
    return MatrixSlice<double>(p, n_cols, stride, SliceAxis::Row);
}
MatrixSlice<const double> Matrix::operator()(std::size_t row, std::nullopt_t) const & noexcept
{
    check_bounds(row,0);
    std::size_t stride = 
        layout==Layout::RowMajor ? 1:n_rows;
    const double* p = 
        layout==Layout::RowMajor
        ? data.data() + n_cols*row
        : data.data() + row;
    return MatrixSlice<const double>(p, n_cols, stride, SliceAxis::Row);
}
MatrixSlice<double> Matrix::operator()(std::nullopt_t, std::size_t col) & noexcept
{
    std::size_t stride = 
        layout==Layout::ColMajor ? 1:n_cols;
    double* p = 
        layout==Layout::ColMajor
        ? data.data() + n_rows*col
        : data.data() + col;
    return MatrixSlice<double>(p, n_rows, stride, SliceAxis::Column);
}
MatrixSlice<const double> Matrix::operator()(std::nullopt_t, std::size_t col) const & noexcept
{
    std::size_t stride = 
        layout==Layout::ColMajor ? 1:n_cols;
    const double* p = 
        layout==Layout::ColMajor
        ? data.data() + n_rows*col
        : data.data() + col;
    return MatrixSlice<const double>(p, n_rows, stride, SliceAxis::Column);
}

}