#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "matrix.h"

namespace lab5
{

struct Table
{
    std::vector<std::string> columns;
    std::vector<bool> numeric;
    std::vector<std::vector<std::optional<std::string>>> values;
    std::vector<std::size_t> source_indices;
    std::size_t target = 0;
};

enum class Task { Regression, Classification };
enum class Metric { Mse, Mae, R2, Accuracy, Precision, Recall, F1 };

struct ForestConfig
{
    Task task = Task::Regression;
    Metric scoring = Metric::Mse;
    std::size_t n_estimators = 100;
    std::size_t max_depth = static_cast<std::size_t>(-1);
    std::size_t min_samples_split = 2;
    std::size_t min_samples_leaf = 1;
    std::size_t max_samples = 0;
    std::size_t n_jobs = 1;
    bool bootstrap = true;
    std::uint32_t random_state = 42;
    std::string max_features = "default";
};

struct PreprocessingConfig
{
    std::string numeric_imputation = "median";
    std::string numeric_scaling = "none";
    std::string categorical_imputation = "most_frequent";
    std::string categorical_encoding = "one_hot";
};

struct FeatureImportance
{
    std::string feature;
    double mean = 0;
    double standard_deviation = 0;
};

Table read_csv(const std::string& path, const std::string& target);
void write_csv(const Table& table, const std::string& path);
Table select_rows(const Table& table, const std::vector<std::size_t>& rows);
std::map<std::string, std::string> read_yaml(const std::string& path);
std::map<std::string, std::string> parse_arguments(int argc, char** argv);
PreprocessingConfig load_preprocessing_config(const std::string& path);
ForestConfig load_forest_config(const std::string& path);
std::vector<double> encode_target(const Table& table, Task task,
                                  std::vector<std::string>& classes);
std::vector<std::vector<std::size_t>> make_folds(
    const Table& table, Task task, std::size_t count, std::uint32_t seed);
double metric_score(Metric metric, const std::vector<double>& actual,
                    const std::vector<double>& predicted,
                    const std::vector<double>& classes = {});
std::string metric_name(Metric metric);
std::string metric_key(Metric metric);
bool is_higher_better(Metric metric);

class Preprocessor
{
public:
    explicit Preprocessor(PreprocessingConfig config);
    void fit(const Table& train);
    ds::Matrix transform(const Table& input) const;
    std::vector<std::string> feature_names() const;

private:
    struct Feature
    {
        std::size_t column = 0;
        bool numeric = false;
        double fill = 0;
        std::string categorical_fill;
        double center = 0;
        double scale = 1;
        std::vector<std::string> categories;
    };

    PreprocessingConfig config_;
    std::vector<Feature> features_;
    std::vector<std::string> output_names_;
    bool fitted_ = false;
};

int prepare_data(const std::map<std::string, std::string>& args);
int tune_model(const std::map<std::string, std::string>& args);
int evaluate_model(const std::map<std::string, std::string>& args);
void print_help(const std::string& app);

} // namespace lab5
