#include "lab5_internal.h"

namespace lab5::detail
{
std::vector<std::string> search_values(
    const std::map<std::string, std::string>& config,
    const std::string& parameter, const std::string& base_path)
{
    const std::string prefix = "search.parameters." + parameter + ".";
    const auto values = config.find(prefix + "values");
    if (values != config.end())
        return parse_values(values->second);
    const auto start = config.find(prefix + "start");
    const auto stop = config.find(prefix + "stop");
    const auto step = config.find(prefix + "step");
    if (start != config.end() && stop != config.end() && step != config.end())
    {
        const auto first = parse_integer<long long>(start->second, parameter);
        const auto last = parse_integer<long long>(stop->second, parameter);
        const auto increment = parse_integer<long long>(step->second, parameter);
        if (increment <= 0 || first > last)
            throw std::invalid_argument("Invalid integer search range for " + parameter);
        std::vector<std::string> result;
        for (long long value = first; value <= last; value += increment)
        {
            result.push_back(std::to_string(value));
            if (value > std::numeric_limits<long long>::max() - increment)
                break;
        }
        return result;
    }
    const auto base = config.find(base_path);
    if (base == config.end())
        throw std::invalid_argument("Missing model parameter " + base_path + ".");
    return {base->second};
}

std::string depth_text(std::size_t value)
{
    return value == std::numeric_limits<std::size_t>::max()
        ? "null" : std::to_string(value);
}

void write_best_config(const ForestConfig& config, const std::string& path)
{
    ensure_parent(path);
    std::ofstream output(path);
    if (!output)
        throw std::runtime_error("Cannot write best model config: " + path);
    output << "task: "
           << (config.task == Task::Regression ? "regression" : "classification")
           << "\nscoring: " << metric_key(config.scoring)
           << "\nmodel:\n  type: random_forest\n  params:\n"
           << "    max_depth: " << depth_text(config.max_depth)
           << "\n    n_estimators: " << config.n_estimators
           << "\n    max_features: " << config.max_features
           << "\n    min_samples_split: " << config.min_samples_split
           << "\n    min_samples_leaf: " << config.min_samples_leaf
           << "\n    bootstrap: " << (config.bootstrap ? "true" : "false")
           << "\n    max_samples: " << config.max_samples
           << "\n    random_state: " << config.random_state
           << "\n    n_jobs: " << config.n_jobs << '\n';
    if (!output)
        throw std::runtime_error("Failed writing best model config: " + path);
}

} // namespace lab5::detail

namespace lab5
{
using namespace detail;

int tune_model(const std::map<std::string, std::string>& args)
{
    const std::string train_path = required(args, "train");
    const std::string preprocessing_path = required(args, "preprocessing-config");
    const std::string config_path = required(args, "config");
    const std::string results_path = required(args, "results-output");
    const std::string best_path = required(args, "best-config-output");
    Table train = read_csv(train_path, required(args, "target"));
    const auto preprocessing = load_preprocessing_config(preprocessing_path);
    const auto config_values = read_yaml(config_path);
    ForestConfig base = config_from_values(config_values);
    if (clean_config_value(config_values, "model.type", "random_forest") != "random_forest")
        throw std::invalid_argument("model.type must be random_forest.");
    std::vector<std::string> class_names;
    static_cast<void>(encode_target(train, base.task, class_names));
    const auto folds = make_folds(
        train, base.task,
        parse_integer<std::size_t>(
            clean_config_value(config_values, "cv.n_splits", "5"), "cv.n_splits"),
        parse_integer<std::uint32_t>(
            clean_config_value(config_values, "cv.random_state", "17"), "cv.random_state"));
    if (base.scoring == Metric::R2 &&
        std::any_of(folds.begin(), folds.end(), [](const auto& fold) {
            return fold.size() < 2;
        }))
        throw std::invalid_argument("R2 scoring requires at least two rows per validation fold.");
    const std::vector<std::string> parameter_names = {
        "n_estimators", "max_depth", "min_samples_split", "min_samples_leaf",
        "max_features", "max_samples", "bootstrap"
    };
    std::vector<std::pair<std::string, std::vector<std::string>>> dimensions;
    std::size_t candidate_count = 1;
    const std::vector<std::string> paths = {
        "model.params.n_estimators", "model.params.max_depth",
        "model.params.min_samples_split", "model.params.min_samples_leaf",
        "model.params.max_features", "model.params.max_samples",
        "model.params.bootstrap"
    };
    for (std::size_t i = 0; i < parameter_names.size(); ++i)
    {
        auto values = search_values(config_values, parameter_names[i], paths[i]);
        if (values.size() > std::numeric_limits<std::size_t>::max() / candidate_count)
            throw std::invalid_argument("Search grid is too large.");
        candidate_count *= values.size();
        dimensions.emplace_back(parameter_names[i], std::move(values));
    }
    const std::string method = clean_config_value(config_values, "search.method", "grid");
    if (method != "grid")
        throw std::invalid_argument("This CLI supports deterministic grid search only.");
    const std::size_t training_count = candidate_count * folds.size();
    std::cout << "Candidates: " << candidate_count << ", planned fits: "
              << training_count << '\n';

    ensure_parent(results_path);
    std::ofstream output(results_path);
    if (!output)
        throw std::runtime_error("Cannot write search results: " + results_path);
    output << "Candidate,Valid,Reason,Mean,Std";
    for (std::size_t fold = 0; fold < folds.size(); ++fold)
        output << ",Fold" << fold + 1;
    output << ",n_estimators,max_depth,min_samples_split,min_samples_leaf,"
              "max_features,max_samples,bootstrap\n" << std::setprecision(12);

    bool found_valid = false;
    double best_score = 0;
    ForestConfig best = base;
    std::vector<std::size_t> positions(dimensions.size(), 0);
    for (std::size_t candidate = 0; candidate < candidate_count; ++candidate)
    {
        std::map<std::string, std::string> overrides;
        for (std::size_t dimension = 0; dimension < dimensions.size(); ++dimension)
            overrides["model.params." + dimensions[dimension].first] =
                dimensions[dimension].second[positions[dimension]];
        ForestConfig current = config_from_values(config_values, overrides);
        std::vector<double> scores;
        bool valid = true;
        std::string reason;
        try
        {
            for (const auto& validation_rows : folds)
            {
                std::vector<bool> is_validation(train.source_indices.size(), false);
                for (std::size_t row : validation_rows)
                    is_validation[row] = true;
                std::vector<std::size_t> fit_rows;
                fit_rows.reserve(train.source_indices.size() - validation_rows.size());
                for (std::size_t row = 0; row < is_validation.size(); ++row)
                    if (!is_validation[row])
                        fit_rows.push_back(row);
                const Table fold_train = select_rows(train, fit_rows);
                const Table fold_valid = select_rows(train, validation_rows);
                const Evaluation evaluation = train_and_predict(
                    fold_train, fold_valid, current.task, preprocessing,
                    current, class_names);
                scores.push_back(metric_score(current.scoring, evaluation.actual,
                                              evaluation.predicted,
                                              class_codes(class_names)));
            }
        }
        catch (const std::invalid_argument& error)
        {
            valid = false;
            reason = error.what();
        }
        double mean = 0;
        double standard_deviation = 0;
        if (valid)
        {
            mean = std::accumulate(scores.begin(), scores.end(), 0.0)
                   / static_cast<double>(scores.size());
            for (double score : scores)
                standard_deviation += (score - mean) * (score - mean);
            standard_deviation = std::sqrt(standard_deviation / scores.size());
            if (!found_valid || (is_higher_better(current.scoring)
                    ? mean > best_score : mean < best_score))
            {
                found_valid = true;
                best_score = mean;
                best = current;
            }
        }
        output << candidate + 1 << ',' << (valid ? "true" : "false") << ','
               << csv_escape(reason) << ',' << mean << ',' << standard_deviation;
        for (double score : scores)
            output << ',' << score;
        output << ',' << current.n_estimators << ','
               << depth_text(current.max_depth) << ','
               << current.min_samples_split << ',' << current.min_samples_leaf
               << ',' << current.max_features << ',' << current.max_samples
               << ',' << (current.bootstrap ? "true" : "false") << '\n';
        for (std::size_t dimension = positions.size(); dimension-- > 0;)
        {
            if (++positions[dimension] < dimensions[dimension].second.size())
                break;
            positions[dimension] = 0;
        }
    }
    if (!output)
        throw std::runtime_error("Failed writing search results: " + results_path);
    if (!found_valid)
        throw std::runtime_error("No valid random-forest configuration was found.");
    write_best_config(best, best_path);
    std::cout << "Best " << metric_name(best.scoring) << ": " << best_score
              << "\nSaved best configuration to " << best_path << '\n';
    return 0;
}

} // namespace lab5
