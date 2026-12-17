#include "lab5_internal.h"

namespace lab5::detail
{
model::FeatureSearchParams feature_search(const std::string& value)
{
    if (value == "all" || value == "default")
        return {model::FeatureMode::All, 0};
    if (value == "sqrt")
        return {model::FeatureMode::Sqrt, 0};
    const auto count = parse_integer<std::size_t>(value, "max_features");
    if (count == 0)
        throw std::invalid_argument("max_features must be positive.");
    return {model::FeatureMode::Count, count};
}

std::unique_ptr<model::IModel> make_model(const ForestConfig& config)
{
    const auto features = feature_search(config.max_features);
    if (config.task == Task::Classification)
        return std::make_unique<model::RandomForestClassifier>(
            config.min_samples_split, config.min_samples_leaf,
            config.random_state, config.n_jobs, features, config.max_depth,
            config.n_estimators, config.bootstrap, config.max_samples);
    return std::make_unique<model::RandomForestRegressor>(
        config.min_samples_split, config.min_samples_leaf,
        config.random_state, config.n_jobs, features, config.max_depth,
        config.n_estimators, config.bootstrap, config.max_samples);
}

Evaluation train_and_predict(const Table& train, const Table& test, Task task,
                             const PreprocessingConfig& preprocessing,
                             const ForestConfig& config,
                             const std::vector<std::string>& classes)
{
    Preprocessor transformer(preprocessing);
    transformer.fit(train);
    const ds::Matrix train_features = transformer.transform(train);
    const ds::Matrix test_features = transformer.transform(test);
    const auto target = fold_targets(train, task, classes);
    Evaluation result;
    result.actual = fold_targets(test, task, classes);
    auto model = make_model(config);
    model->fit(train_features, target);
    result.predicted = model->predict(test_features);
    return result;
}

std::vector<std::size_t> all_row_indices(const Table& table)
{
    std::vector<std::size_t> rows(table.source_indices.size());
    std::iota(rows.begin(), rows.end(), 0);
    return rows;
}

} // namespace lab5::detail

