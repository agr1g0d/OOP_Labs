#include "lab5_internal.h"

#include <cxxopts.hpp>

namespace lab5::detail
{
std::string clean_config_value(const std::map<std::string, std::string>& values,
                               const std::string& key,
                               const std::string& fallback)
{
    const auto found = values.find(key);
    return found == values.end() ? fallback : unquote(found->second);
}

ForestConfig config_from_values(
    const std::map<std::string, std::string>& values,
    const std::map<std::string, std::string>& overrides)
{
    auto get = [&](const std::string& key, const std::string& fallback) {
        const auto overridden = overrides.find(key);
        if (overridden != overrides.end())
            return overridden->second;
        return clean_config_value(values, key, fallback);
    };
    ForestConfig config;
    config.task = parse_task(get("task", "regression"));
    config.scoring = parse_metric(get("scoring",
                                      config.task == Task::Regression ? "mse" : "f1"));
    const bool classification_metric =
        config.scoring == Metric::Accuracy || config.scoring == Metric::Precision ||
        config.scoring == Metric::Recall || config.scoring == Metric::F1;
    if ((config.task == Task::Classification) != classification_metric)
        throw std::invalid_argument("scoring metric does not match task.");
    config.n_estimators = parse_integer<std::size_t>(
        get("model.params.n_estimators", "100"), "n_estimators");
    config.min_samples_split = parse_integer<std::size_t>(
        get("model.params.min_samples_split", "2"), "min_samples_split");
    config.min_samples_leaf = parse_integer<std::size_t>(
        get("model.params.min_samples_leaf", "1"), "min_samples_leaf");
    config.n_jobs = parse_integer<std::size_t>(
        get("model.params.n_jobs", "1"), "n_jobs");
    config.random_state = parse_integer<std::uint32_t>(
        get("model.params.random_state", "42"), "random_state");
    config.max_samples = parse_integer<std::size_t>(
        get("model.params.max_samples", "0"), "max_samples");
    config.bootstrap = lower(get("model.params.bootstrap", "true")) == "true";
    config.max_features = get("model.params.max_features", "default");
    if (config.max_features == "default")
        config.max_features = config.task == Task::Classification ? "sqrt" : "all";
    const std::string depth = lower(get("model.params.max_depth", "null"));
    config.max_depth = (depth == "null" || depth == "none")
        ? std::numeric_limits<std::size_t>::max()
        : parse_integer<std::size_t>(depth, "max_depth");
    if (config.max_depth == 0)
        throw std::invalid_argument("max_depth must be positive or null.");
    if (config.n_estimators == 0 || config.n_jobs == 0 ||
        config.min_samples_split < 2 || config.min_samples_leaf == 0)
        throw std::invalid_argument("Forest parameters are outside their valid range.");
    return config;
}

} // namespace lab5::detail

namespace lab5
{
using namespace detail;

std::map<std::string, std::string> read_yaml(const std::string& path)
{
    std::ifstream input(path);
    if (!input)
        throw std::runtime_error("Cannot open YAML config: " + path);
    std::map<std::string, std::string> result;
    std::vector<std::pair<std::size_t, std::string>> parents;
    std::string line;
    while (std::getline(input, line))
    {
        const std::size_t indent = line.find_first_not_of(' ');
        if (indent == std::string::npos || line[indent] == '#')
            continue;
        std::string content = trim(line.substr(indent));
        const auto comment = content.find(" #");
        if (comment != std::string::npos)
            content.erase(comment);
        const auto separator = content.find(':');
        if (separator == std::string::npos)
            throw std::runtime_error("Invalid YAML entry in " + path + ": " + line);
        const std::string key = trim(content.substr(0, separator));
        const std::string value = trim(content.substr(separator + 1));
        if (key.empty())
            throw std::runtime_error("Empty YAML key in " + path);
        while (!parents.empty() && parents.back().first >= indent)
            parents.pop_back();
        std::string full_key;
        for (const auto& [level, parent] : parents)
        {
            static_cast<void>(level);
            if (!full_key.empty())
                full_key.push_back('.');
            full_key += parent;
        }
        if (!full_key.empty())
            full_key.push_back('.');
        full_key += key;
        if (value.empty())
            parents.emplace_back(indent, key);
        else
            result[full_key] = value;
    }
    return result;
}

std::map<std::string, std::string> parse_arguments(int argc, char** argv)
{
    cxxopts::Options options("Lab5", "Lab5 command-line options");
    options.add_options()
        ("h,help", "Print available options")
        ("input", "Input CSV path", cxxopts::value<std::string>()
            ->default_value("../data/Autism-Adult-Data.csv"))
        ("target", "Target column", cxxopts::value<std::string>())
        ("train-output", "Training CSV output path", cxxopts::value<std::string>())
        ("test-output", "Test CSV output path", cxxopts::value<std::string>())
        ("stats-output", "Statistics output path", cxxopts::value<std::string>())
        ("task", "Task type", cxxopts::value<std::string>())
        ("test-size", "Test split size", cxxopts::value<std::string>()
            ->default_value("0.2"))
        ("random-state", "Random seed", cxxopts::value<std::string>()
            ->default_value("42"))
        ("feature", "Feature column", cxxopts::value<std::string>())
        ("train", "Training dataset path", cxxopts::value<std::string>())
        ("test", "Test dataset path", cxxopts::value<std::string>())
        ("preprocessing-config", "Preprocessing config path", cxxopts::value<std::string>())
        ("config", "Model config path", cxxopts::value<std::string>())
        ("results-output", "Results output path", cxxopts::value<std::string>())
        ("best-config-output", "Best config output path", cxxopts::value<std::string>())
        ("model-config", "Model config path", cxxopts::value<std::string>())
        ("metrics-output", "Metrics output path", cxxopts::value<std::string>())
        ("predictions-output", "Predictions output path", cxxopts::value<std::string>())
        ("feature-importance", "Calculate feature importance",
            cxxopts::value<bool>()
            ->default_value("false")
            ->implicit_value("true"))
        ("importance-repeats", "Feature importance repeats",
            cxxopts::value<std::string>()
            ->default_value("5"))
        ("importance-random-state", "Feature importance seed",
            cxxopts::value<std::string>()
            ->default_value("123"))
        ("importance-output", "Feature importance output path", cxxopts::value<std::string>());

    const auto parsed = options.parse(argc, argv);
    if (!parsed.unmatched().empty())
        throw std::invalid_argument("Unexpected argument: " + parsed.unmatched().front());

    std::map<std::string, std::string> result;
    if (parsed.count("help") != 0)
    {
        result["help"] = "true";
        return result;
    }

    for (const auto& option : parsed.defaults())
        if (option.key() != "feature-importance")
            result[option.key()] = option.value();

    const std::vector<std::string> value_options = {
        "input", "target", "train-output", "test-output", "stats-output",
        "task", "test-size", "random-state", "feature", "train", "test",
        "preprocessing-config", "config", "results-output", "best-config-output",
        "model-config", "metrics-output", "predictions-output",
        "importance-repeats", "importance-random-state", "importance-output"
    };
    for (const auto& key : value_options)
        if (parsed.count(key) != 0)
            result[key] = parsed[key].as<std::string>();

    if (parsed.count("feature-importance") != 0 &&
        parsed["feature-importance"].as<bool>())
    {
        result["feature-importance"] = "true";
    }

    return result;
}

PreprocessingConfig load_preprocessing_config(const std::string& path)
{
    const auto values = read_yaml(path);
    PreprocessingConfig result;
    if (values.contains("numeric.imputation"))
        result.numeric_imputation = unquote(values.at("numeric.imputation"));
    if (values.contains("numeric.scaling"))
        result.numeric_scaling = unquote(values.at("numeric.scaling"));
    if (values.contains("categorical.imputation"))
        result.categorical_imputation = unquote(values.at("categorical.imputation"));
    if (values.contains("categorical.encoding"))
        result.categorical_encoding = unquote(values.at("categorical.encoding"));
    if (result.numeric_imputation != "median" &&
        result.numeric_imputation != "mean" &&
        result.numeric_imputation != "zero")
        throw std::invalid_argument("numeric.imputation must be median, mean, or zero.");
    if (result.numeric_scaling != "none" &&
        result.numeric_scaling != "min-max" &&
        result.numeric_scaling != "standard" &&
        result.numeric_scaling != "robust")
        throw std::invalid_argument("numeric.scaling must be none, min-max, standard, or robust.");
    if (result.categorical_imputation != "most_frequent" &&
        result.categorical_imputation != "missing")
        throw std::invalid_argument("categorical.imputation must be most_frequent or missing.");
    if (result.categorical_encoding != "one_hot" &&
        result.categorical_encoding != "ordinal")
        throw std::invalid_argument("categorical.encoding must be one_hot or ordinal.");
    return result;
}

ForestConfig load_forest_config(const std::string& path)
{
    const auto values = read_yaml(path);
    const auto type = clean_config_value(values, "model.type", "random_forest");
    if (type != "random_forest")
        throw std::invalid_argument("model.type must be random_forest for Lab5 star.");
    return config_from_values(values);
}

} // namespace lab5
