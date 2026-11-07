#pragma once

#include <vector>
#include <string>
#include <span>
#include "dataset_utility.h"
#include "slice.h"

namespace ds
{

enum class Layout { RowMajor, ColMajor };


class Matrix
{
    std::size_t n_rows;
    std::size_t n_cols;
    std::vector<std::string> features;
    std::vector<double> data;
    Layout layout;

    void check_bounds(std::size_t i, std::size_t j) const;
public:
    Matrix() = default;
    Matrix(std::size_t n_rows, std::size_t n_cols, 
        std::vector<std::string> features, 
        std::vector<double> data, 
        Layout layout = Layout::RowMajor);
    Matrix(std::vector<EncodedColumn> encoded_data, std::size_t rows);
    Matrix(const std::string& path);

    void load(const std::string& path);

    inline std::size_t get_rows() const { return n_rows; };
    inline std::size_t get_cols() const { return n_cols; };
    inline std::span<const double> get_data() const { return data; };
    inline std::span<const std::string> get_features() const { return features; };
    
    std::span<const double> operator[](std::size_t i) const;
    std::span<double> operator[](std::size_t i);
    const double& at(std::size_t i, std::size_t j) const;
    double& at(std::size_t i, std::size_t j);

    double& operator()(std::size_t row, std::size_t col) & noexcept;
    const double& operator()(std::size_t row, std::size_t col) const & noexcept;

    MatrixSlice<double> operator()(std::size_t row, std::nullopt_t) & noexcept;
    MatrixSlice<const double> operator()(std::size_t row, std::nullopt_t) const & noexcept;

    MatrixSlice<double> operator()(std::nullopt_t, std::size_t col) & noexcept;
    MatrixSlice<const double> operator()(std::nullopt_t, std::size_t col) const & noexcept;

    double& operator()(std::size_t row, std::size_t col) && = delete;
    const double& operator()(std::size_t row, std::size_t col) const && = delete;
    MatrixSlice<double> operator()(std::size_t row, std::nullopt_t) && = delete;
    MatrixSlice<const double> operator()(std::size_t row, std::nullopt_t) const && = delete;
    MatrixSlice<double> operator()(std::nullopt_t, std::size_t col) && = delete;
    MatrixSlice<const double> operator()(std::nullopt_t, std::size_t col) const && = delete;
};

}



