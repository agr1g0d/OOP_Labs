#include "lab5_internal.h"

namespace lab5::detail
{
std::vector<double> numeric_targets(const Table& table)
{
    std::vector<double> result;
    result.reserve(table.values[table.target].size());
    for (const auto& value : table.values[table.target])
    {
        double number = 0;
        if (!value || !parse_number(*value, number))
            throw std::invalid_argument("Regression target must contain finite numbers.");
        result.push_back(number);
    }
    return result;
}

std::vector<double> fold_targets(const Table& table, Task task,
                                 const std::vector<std::string>& classes)
{
    if (task == Task::Regression)
        return numeric_targets(table);
    std::map<std::string, double> codes;
    for (std::size_t i = 0; i < classes.size(); ++i)
        codes.emplace(classes[i], static_cast<double>(i));
    std::vector<double> result;
    for (const auto& value : table.values[table.target])
    {
        if (!value || !codes.contains(*value))
            throw std::invalid_argument("Target class is missing from training data.");
        result.push_back(codes.at(*value));
    }
    return result;
}

std::vector<double> class_codes(const std::vector<std::string>& classes)
{
    std::vector<double> result(classes.size());
    std::iota(result.begin(), result.end(), 0.0);
    return result;
}

} // namespace lab5::detail

namespace lab5
{
using namespace detail;

std::vector<double> encode_target(const Table& table, Task task,
                                  std::vector<std::string>& classes)
{
    classes.clear();
    if (task == Task::Regression)
        return numeric_targets(table);
    std::set<std::string> unique;
    for (const auto& value : table.values[table.target])
    {
        if (!value)
            throw std::invalid_argument("Target column contains missing values.");
        unique.insert(*value);
    }
    classes.assign(unique.begin(), unique.end());
    std::map<std::string, double> codes;
    for (std::size_t i = 0; i < classes.size(); ++i)
        codes.emplace(classes[i], static_cast<double>(i));
    std::vector<double> result;
    result.reserve(table.values[table.target].size());
    for (const auto& value : table.values[table.target])
        result.push_back(codes.at(*value));
    return result;
}

std::vector<std::vector<std::size_t>> make_folds(
    const Table& table, Task task, std::size_t count, std::uint32_t seed)
{
    if (count < 2 || count > table.source_indices.size())
        throw std::invalid_argument("cv.n_splits must be between 2 and train row count.");
    std::vector<std::vector<std::size_t>> folds(count);
    std::mt19937 generator(seed);
    if (task == Task::Classification)
    {
        std::map<std::string, std::vector<std::size_t>> by_class;
        for (std::size_t i = 0; i < table.source_indices.size(); ++i)
        {
            const auto& value = table.values[table.target][i];
            if (!value)
                throw std::invalid_argument("Classification target contains missing values.");
            by_class[*value].push_back(i);
        }
        for (auto& [label, rows] : by_class)
        {
            static_cast<void>(label);
            if (rows.size() < count)
                throw std::invalid_argument(
                    "Each classification class must contain at least cv.n_splits rows.");
            std::shuffle(rows.begin(), rows.end(), generator);
            for (std::size_t i = 0; i < rows.size(); ++i)
                folds[i % count].push_back(rows[i]);
        }
    }
    else
    {
        std::vector<std::size_t> rows = all_row_indices(table);
        std::shuffle(rows.begin(), rows.end(), generator);
        for (std::size_t i = 0; i < rows.size(); ++i)
            folds[i % count].push_back(rows[i]);
    }
    for (auto& fold : folds)
        std::sort(fold.begin(), fold.end());
    return folds;
}

double metric_score(Metric metric, const std::vector<double>& actual,
                    const std::vector<double>& predicted,
                    const std::vector<double>& classes)
{
    if (actual.empty() || actual.size() != predicted.size())
        throw std::invalid_argument("Metric inputs must be non-empty and have equal sizes.");
    if (metric == Metric::Mse || metric == Metric::Mae || metric == Metric::R2)
    {
        double error = 0;
        if (metric == Metric::Mse)
        {
            for (std::size_t i = 0; i < actual.size(); ++i)
                error += (actual[i] - predicted[i]) * (actual[i] - predicted[i]);
            return error / static_cast<double>(actual.size());
        }
        if (metric == Metric::Mae)
        {
            for (std::size_t i = 0; i < actual.size(); ++i)
                error += std::abs(actual[i] - predicted[i]);
            return error / static_cast<double>(actual.size());
        }
        if (actual.size() < 2)
            throw std::invalid_argument("R2 requires at least two observations.");
        const double mean = std::accumulate(actual.begin(), actual.end(), 0.0)
                            / static_cast<double>(actual.size());
        double total = 0;
        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            error += (actual[i] - predicted[i]) * (actual[i] - predicted[i]);
            total += (actual[i] - mean) * (actual[i] - mean);
        }
        if (total <= epsilon)
            return error <= epsilon ? 1.0 : 0.0;
        return 1.0 - error / total;
    }

    std::vector<double> labels = classes;
    if (labels.empty())
    {
        labels = actual;
        labels.insert(labels.end(), predicted.begin(), predicted.end());
        std::sort(labels.begin(), labels.end());
        labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
    }
    std::size_t correct = 0;
    for (std::size_t i = 0; i < actual.size(); ++i)
        if (actual[i] == predicted[i])
            ++correct;
    double precision_sum = 0;
    double recall_sum = 0;
    double f1_sum = 0;
    for (double label : labels)
    {
        std::size_t true_positive = 0;
        std::size_t false_positive = 0;
        std::size_t false_negative = 0;
        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            if (actual[i] == label && predicted[i] == label)
                ++true_positive;
            else if (actual[i] != label && predicted[i] == label)
                ++false_positive;
            else if (actual[i] == label && predicted[i] != label)
                ++false_negative;
        }
        const double precision = true_positive + false_positive == 0 ? 0
            : static_cast<double>(true_positive) / (true_positive + false_positive);
        const double recall = true_positive + false_negative == 0 ? 0
            : static_cast<double>(true_positive) / (true_positive + false_negative);
        const double f1 = precision + recall == 0 ? 0
            : 2 * precision * recall / (precision + recall);
        precision_sum += precision;
        recall_sum += recall;
        f1_sum += f1;
    }
    if (metric == Metric::Accuracy)
        return static_cast<double>(correct) / actual.size();
    const double class_count = static_cast<double>(labels.size());
    if (metric == Metric::Precision) return precision_sum / class_count;
    if (metric == Metric::Recall) return recall_sum / class_count;
    return f1_sum / class_count;
}

std::string metric_name(Metric metric)
{
    switch (metric)
    {
        case Metric::Mse: return "MSE";
        case Metric::Mae: return "MAE";
        case Metric::R2: return "R2";
        case Metric::Accuracy: return "Accuracy";
        case Metric::Precision: return "Macro-precision";
        case Metric::Recall: return "Macro-recall";
        case Metric::F1: return "Macro-F1";
    }
    throw std::invalid_argument("Unsupported metric.");
}

std::string metric_key(Metric metric)
{
    switch (metric)
    {
        case Metric::Mse: return "mse";
        case Metric::Mae: return "mae";
        case Metric::R2: return "r2";
        case Metric::Accuracy: return "accuracy";
        case Metric::Precision: return "precision";
        case Metric::Recall: return "recall";
        case Metric::F1: return "f1";
    }
    throw std::invalid_argument("Unsupported metric.");
}

bool is_higher_better(Metric metric)
{
    return metric != Metric::Mse && metric != Metric::Mae;
}

} // namespace lab5
