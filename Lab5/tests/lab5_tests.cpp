#include "lab5.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace
{

void require(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

bool close(double left, double right)
{
    return std::abs(left - right) < 1e-10;
}

lab5::Table sample_table()
{
    lab5::Table table;
    table.columns = {"amount", "color", "label"};
    table.numeric = {true, false, false};
    table.target = 2;
    table.source_indices = {0, 1, 2, 3, 4, 5};
    table.values = {
        {std::string("1"), std::string("2"), std::string("3"),
         std::string("4"), std::string("5"), std::string("6")},
        {std::string("red"), std::string("blue"), std::string("red"),
         std::string("blue"), std::string("red"), std::string("blue")},
        {std::string("no"), std::string("no"), std::string("no"),
         std::string("yes"), std::string("yes"), std::string("yes")}
    };
    return table;
}

void test_metrics()
{
    const std::vector<double> actual{0, 0, 1, 1};
    const std::vector<double> predicted{0, 0, 0, 1};
    const std::vector<double> classes{0, 1};
    require(close(lab5::metric_score(lab5::Metric::Accuracy, actual, predicted,
                                     classes), 0.75),
            "Accuracy should count each observation once.");
    require(close(lab5::metric_score(lab5::Metric::F1, actual, predicted,
                                     classes), 11.0 / 15.0),
            "Macro-F1 should average per-class F1.");
    require(close(lab5::metric_score(lab5::Metric::R2, {2, 2}, {2, 2}), 1.0),
            "R2 for a constant target and exact predictions should be one.");
}

void test_preprocessing_and_folds()
{
    const auto table = sample_table();
    lab5::Preprocessor preprocessing({});
    preprocessing.fit(lab5::select_rows(table, {0, 1, 2, 3}));
    const auto test = lab5::select_rows(table, {4});
    const auto transformed = preprocessing.transform(test);
    require(transformed.rows() == 1 && transformed.cols() == 3,
            "One-hot encoding should preserve rows and use training categories.");

    lab5::Table unseen = test;
    unseen.values[1][0] = "green";
    const auto transformed_unseen = preprocessing.transform(unseen);
    require(transformed_unseen(0, 1) == 0 && transformed_unseen(0, 2) == 0,
            "Unknown categories should be encoded as zeros.");

    const auto folds = lab5::make_folds(table, lab5::Task::Classification, 3, 17);
    require(folds.size() == 3, "The requested number of folds should be created.");
    std::vector<unsigned int> appearances(table.source_indices.size(), 0);
    for (const auto& fold : folds)
    {
        require(fold.size() == 2, "Stratified folds should balance this dataset.");
        for (auto row : fold)
            ++appearances[row];
    }
    for (auto count : appearances)
        require(count == 1, "Each training row should validate exactly once.");
}

void test_argument_defaults()
{
    char program[] = "prepare_data";
    char input[] = "--input";
    char input_value[] = "data.csv";
    char* argv[] = {program, input, input_value};
    const auto args = lab5::parse_arguments(3, argv);
    require(args.at("input") == "data.csv",
            "The supplied input path should be preserved.");
    require(args.at("test-size") == "0.2",
            "test-size should default to 0.2.");
    require(args.at("random-state") == "42",
            "random-state should default to 42.");

    char importance[] = "--feature-importance";
    char* importance_argv[] = {program, importance};
    const auto importance_args = lab5::parse_arguments(2, importance_argv);
    require(importance_args.contains("feature-importance"),
            "Bare --feature-importance should enable feature importance.");
    char* defaults_argv[] = {program};
    const auto defaults_args = lab5::parse_arguments(1, defaults_argv);
    require(defaults_args.at("input") == "../data/Autism-Adult-Data.csv",
            "input should default to the sample dataset.");
    require(!defaults_args.contains("feature-importance"),
            "Feature importance should remain disabled by default.");
    require(importance_args.at("importance-repeats") == "5",
            "importance-repeats should default to 5.");
    require(importance_args.at("importance-random-state") == "123",
            "importance-random-state should default to 123.");
}

} // namespace

int main()
{
    try
    {
        test_metrics();
        test_preprocessing_and_folds();
        test_argument_defaults();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
