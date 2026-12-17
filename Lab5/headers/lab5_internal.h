#pragma once

#include "lab5.h"
#include "forest.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <ostream>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace lab5::detail
{

inline constexpr const char* missing_value = "?";
inline constexpr const char* row_index_column = "__lab5_index";
inline constexpr double epsilon = 1e-12;

std::string trim(std::string value);
std::string unquote(std::string value);
std::vector<std::string> parse_csv_row(const std::string& line);
std::string csv_escape(const std::string& value);
bool parse_number(const std::string& value, double& number);
std::string lower(std::string value);
std::string required(const std::map<std::string, std::string>& values,
                     const std::string& key);
std::string value_or(const std::map<std::string, std::string>& values,
                     const std::string& key, const std::string& fallback);
double parse_real(const std::string& text, const std::string& name);
std::vector<std::string> parse_values(const std::string& text);
Task parse_task(const std::string& value);
Metric parse_metric(const std::string& value);
std::string json_escape(const std::string& value);
void ensure_parent(const std::string& path);

template <typename Number>
Number parse_integer(const std::string& text, const std::string& name)
{
    std::size_t consumed = 0;
    unsigned long long parsed = 0;
    try
    {
        if constexpr (std::is_signed_v<Number>)
        {
            const long long signed_value = std::stoll(text, &consumed);
            if (consumed != text.size())
                throw std::invalid_argument("trailing characters");
            if (signed_value < std::numeric_limits<Number>::min() ||
                signed_value > std::numeric_limits<Number>::max())
                throw std::out_of_range("value is out of range");
            return static_cast<Number>(signed_value);
        }
        else
        {
            if (!text.empty() && text.front() == '-')
                throw std::invalid_argument("negative unsigned value");
            parsed = std::stoull(text, &consumed);
            if (consumed != text.size() ||
                parsed > std::numeric_limits<Number>::max())
                throw std::out_of_range("value is out of range");
            return static_cast<Number>(parsed);
        }
    }
    catch (const std::exception&)
    {
        throw std::invalid_argument("Invalid integer for " + name + ": " + text);
    }
}

std::vector<double> numeric_targets(const Table& table);
std::vector<double> fold_targets(const Table& table, Task task,
                                 const std::vector<std::string>& classes);
std::vector<double> class_codes(const std::vector<std::string>& classes);
std::vector<std::size_t> all_row_indices(const Table& table);
std::vector<std::string> search_values(
    const std::map<std::string, std::string>& config,
    const std::string& parameter, const std::string& base_path);
std::string clean_config_value(const std::map<std::string, std::string>& values,
                               const std::string& key,
                               const std::string& fallback);
ForestConfig config_from_values(
    const std::map<std::string, std::string>& values,
    const std::map<std::string, std::string>& overrides = {});
model::FeatureSearchParams feature_search(const std::string& value);
std::unique_ptr<model::IModel> make_model(const ForestConfig& config);

struct Evaluation
{
    std::vector<double> actual;
    std::vector<double> predicted;
};

Evaluation train_and_predict(const Table& train, const Table& test, Task task,
                             const PreprocessingConfig& preprocessing,
                             const ForestConfig& config,
                             const std::vector<std::string>& classes);
std::string depth_text(std::size_t value);
void write_best_config(const ForestConfig& config, const std::string& path);
std::vector<FeatureImportance> permutation_importance(
    const Table& test, const Preprocessor& transformer,
    const model::IModel& trained_model, const ForestConfig& config,
    const std::vector<std::string>& class_names,
    const std::vector<double>& classes, std::size_t repeats,
    std::uint32_t seed);
void write_importance(const std::vector<FeatureImportance>& values,
                      const std::string& path);

} // namespace lab5::detail
