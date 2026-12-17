#include "lab5_internal.h"

namespace lab5::detail
{
void write_predictions(const Table& test, const std::vector<double>& actual,
                       const std::vector<double>& predicted, Task task,
                       const std::vector<std::string>& classes,
                       const std::string& path)
{
    ensure_parent(path);
    std::ofstream output(path);
    if (!output)
        throw std::runtime_error("Cannot write predictions file: " + path);
    output << "Index,Actual,Prediction\n";
    for (std::size_t i = 0; i < actual.size(); ++i)
    {
        output << test.source_indices[i] << ',';
        if (task == Task::Classification)
        {
            output << csv_escape(classes.at(static_cast<std::size_t>(actual[i])))
                   << ','
                   << csv_escape(classes.at(static_cast<std::size_t>(predicted[i])));
        }
        else
            output << std::setprecision(17) << actual[i] << ','
                   << predicted[i];
        output << '\n';
    }
    if (!output)
        throw std::runtime_error("Failed writing predictions file: " + path);
}

void write_metrics(const std::string& path, const std::vector<Metric>& metrics,
                   const std::vector<double>& train_actual,
                   const std::vector<double>& train_predicted,
                   const std::vector<double>& test_actual,
                   const std::vector<double>& test_predicted,
                   const std::vector<double>& classes)
{
    ensure_parent(path);
    std::ofstream output(path);
    if (!output)
        throw std::runtime_error("Cannot write metrics file: " + path);
    output << "Metric,Train,Test\n" << std::setprecision(12);
    for (Metric metric : metrics)
        output << metric_name(metric) << ','
               << metric_score(metric, train_actual, train_predicted, classes) << ','
               << metric_score(metric, test_actual, test_predicted, classes) << '\n';
    if (!output)
        throw std::runtime_error("Failed writing metrics file: " + path);
}

std::vector<FeatureImportance> permutation_importance(
    const Table& test, const Preprocessor& transformer,
    const model::IModel& trained_model, const ForestConfig& config,
    const std::vector<std::string>& class_names,
    const std::vector<double>& classes, std::size_t repeats,
    std::uint32_t seed)
{
    if (repeats == 0)
        throw std::invalid_argument("importance-repeats must be positive.");
    const auto baseline_features = transformer.transform(test);
    const auto actual = fold_targets(test, config.task, class_names);
    const auto baseline_predictions = trained_model.predict(baseline_features);
    const double baseline = metric_score(config.scoring, actual,
                                         baseline_predictions, classes);
    std::mt19937 generator(seed);
    std::vector<FeatureImportance> result;
    result.reserve(test.columns.size() - 1);
    for (std::size_t column = 0; column < test.columns.size(); ++column)
    {
        if (column == test.target)
            continue;
        std::vector<double> changes;
        changes.reserve(repeats);
        for (std::size_t repeat = 0; repeat < repeats; ++repeat)
        {
            Table shuffled = test;
            auto& values = shuffled.values[column];
            std::shuffle(values.begin(), values.end(), generator);
            const auto predictions = trained_model.predict(transformer.transform(shuffled));
            const double permuted = metric_score(config.scoring, actual,
                                                 predictions, classes);
            changes.push_back(is_higher_better(config.scoring)
                ? baseline - permuted : permuted - baseline);
        }
        const double mean = std::accumulate(changes.begin(), changes.end(), 0.0)
                            / static_cast<double>(repeats);
        double variance = 0;
        for (double value : changes)
            variance += (value - mean) * (value - mean);
        variance /= static_cast<double>(repeats);
        result.push_back({test.columns[column], mean, std::sqrt(variance)});
    }
    std::stable_sort(result.begin(), result.end(),
                     [](const auto& left, const auto& right) {
                         return left.mean > right.mean;
                     });
    return result;
}

void write_importance(const std::vector<FeatureImportance>& values,
                      const std::string& path)
{
    ensure_parent(path);
    std::ofstream output(path);
    if (!output)
        throw std::runtime_error("Cannot write feature importance file: " + path);
    output << "Feature,Mean importance,Std\n" << std::setprecision(12);
    for (const auto& value : values)
        output << csv_escape(value.feature) << ',' << value.mean << ','
               << value.standard_deviation << '\n';
    if (!output)
        throw std::runtime_error("Failed writing feature importance file: " + path);
}

} // namespace lab5::detail

namespace lab5
{
using namespace detail;

int evaluate_model(const std::map<std::string, std::string>& args)
{
    const std::string train_path = required(args, "train");
    const std::string test_path = required(args, "test");
    const std::string preprocessing_path = required(args, "preprocessing-config");
    const std::string model_config_path = required(args, "model-config");
    const std::string metrics_path = required(args, "metrics-output");
    const std::string predictions_path = required(args, "predictions-output");
    const std::string target_name = required(args, "target");
    const bool importance_requested = args.contains("feature-importance");
    std::string importance_path;
    std::size_t importance_repeats = 0;
    std::uint32_t importance_seed = 0;
    if (importance_requested)
    {
        importance_path = required(args, "importance-output");
        importance_repeats = parse_integer<std::size_t>(
            value_or(args, "importance-repeats", "5"), "importance-repeats");
        importance_seed = parse_integer<std::uint32_t>(
            value_or(args, "importance-random-state", "123"),
            "importance-random-state");
        if (importance_repeats == 0)
            throw std::invalid_argument("importance-repeats must be positive.");
    }
    Table train = read_csv(train_path, target_name);
    Table test = read_csv(test_path, target_name);
    if (train.columns != test.columns || train.target != test.target)
        throw std::invalid_argument("Train and test data schemas do not match.");
    const auto preprocessing = load_preprocessing_config(preprocessing_path);
    const auto config_values = read_yaml(model_config_path);
    ForestConfig config = config_from_values(config_values);
    if (clean_config_value(config_values, "model.type", "random_forest") != "random_forest")
        throw std::invalid_argument("model.type must be random_forest.");
    std::vector<std::string> class_names;
    const auto train_target = encode_target(train, config.task, class_names);
    const auto test_target = fold_targets(test, config.task, class_names);
    Preprocessor transformer(preprocessing);
    transformer.fit(train);
    const ds::Matrix train_features = transformer.transform(train);
    const ds::Matrix test_features = transformer.transform(test);
    auto model = make_model(config);
    model->fit(train_features, train_target);
    const auto train_predictions = model->predict(train_features);
    const auto test_predictions = model->predict(test_features);
    const auto classes = class_codes(class_names);
    std::vector<Metric> metrics = config.task == Task::Regression
        ? std::vector<Metric>{Metric::Mse, Metric::Mae, Metric::R2}
        : std::vector<Metric>{Metric::Accuracy, Metric::Precision,
                              Metric::Recall, Metric::F1};
    std::vector<std::pair<double, double>> metric_results;
    metric_results.reserve(metrics.size());
    for (Metric metric : metrics)
        metric_results.emplace_back(
            metric_score(metric, train_target, train_predictions, classes),
            metric_score(metric, test_target, test_predictions, classes));
    std::vector<FeatureImportance> importance;
    if (importance_requested)
        importance = permutation_importance(
            test, transformer, *model, config, class_names, classes,
            importance_repeats, importance_seed);
    write_metrics(metrics_path, metrics, train_target, train_predictions,
                  test_target, test_predictions, classes);
    write_predictions(test, test_target, test_predictions, config.task,
                      class_names, predictions_path);
    std::cout << "Metric,Train,Test\n" << std::setprecision(6);
    for (std::size_t i = 0; i < metrics.size(); ++i)
        std::cout << metric_name(metrics[i]) << ',' << metric_results[i].first
                  << ',' << metric_results[i].second << '\n';
    if (importance_requested)
    {
        write_importance(importance, importance_path);
        std::cout << "Saved permutation importance to " << importance_path << '\n';
    }
    return 0;
}

} // namespace lab5
