#include "exc.h"
#include "forest.h"
#include "matrix.h"

#include <cmath>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
struct TestFailure : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

void check(bool condition, const std::string& message)
{
    if (!condition)
        throw TestFailure(message);
}

void check_close(double actual, double expected, const std::string& message)
{
    check(std::abs(actual - expected) < 1e-9, message);
}

template <typename Exception, typename Function>
void check_throws(Function&& function, const std::string& message)
{
    try
    {
        function();
    }
    catch (const Exception&)
    {
        return;
    }
    catch (const std::exception& error)
    {
        throw TestFailure(message + " (unexpected exception: " + error.what() + ")");
    }
    throw TestFailure(message + " (no exception)");
}

ds::Matrix make_matrix()
{
    return {
        8, 2,
        {"feature_0", "feature_1"},
        {0.0, 0.0, 1.0, 0.0, 2.0, 1.0, 3.0, 1.0,
         4.0, 2.0, 5.0, 2.0, 6.0, 3.0, 7.0, 3.0}
    };
}

ds::Matrix make_benchmark_matrix(std::size_t rows)
{
    std::vector<double> data;
    data.reserve(rows * 4);
    for (std::size_t i = 0; i < rows; ++i)
    {
        const double x = static_cast<double>(i);
        data.insert(data.end(), {x, x * x, x + 3.0, x * 0.5});
    }
    return {
        rows, 4,
        {"feature_0", "feature_1", "feature_2", "feature_3"},
        std::move(data)
    };
}

std::vector<double> make_benchmark_target(std::size_t rows)
{
    std::vector<double> target;
    target.reserve(rows);
    for (std::size_t i = 0; i < rows; ++i)
        target.push_back(static_cast<double>(i % 16));
    return target;
}

double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    if (values.size() % 2 == 0)
        return (values[middle - 1] + values[middle]) / 2.0;
    return values[middle];
}

void test_regressor_and_parallel_consistency()
{
    const ds::Matrix features = make_matrix();
    const std::vector<double> target{0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0};
    model::RandomForestRegressor sequential(
        2, 1, 17, 1, {model::FeatureMode::All, 0}, 3, 7, false);
    model::RandomForestRegressor parallel(
        2, 1, 17, 3, {model::FeatureMode::All, 0}, 3, 7, false);

    sequential.fit(features, target);
    parallel.fit(features, target);
    const auto expected = sequential.predict(features);
    const auto actual = parallel.predict(features);
    check(actual.size() == target.size(), "forest returned wrong prediction count");
    for (std::size_t i = 0; i < actual.size(); ++i)
        check_close(actual[i], expected[i],
                    "parallel and sequential regressors must agree");
}

void test_parallel_timing()
{
    constexpr std::size_t repeats = 5;
    constexpr std::size_t rows = 128;
    constexpr std::size_t estimators = 32;
    const ds::Matrix features = make_benchmark_matrix(rows);
    const std::vector<double> target = make_benchmark_target(rows);
    std::vector<double> sequential_fit;
    std::vector<double> parallel_fit;
    std::vector<double> sequential_predict;
    std::vector<double> parallel_predict;

    for (std::size_t repeat = 0; repeat < repeats; ++repeat)
    {
        model::RandomForestRegressor sequential(
            2, 1, 17, 1, {model::FeatureMode::All, 0}, 6, estimators, false);
        model::RandomForestRegressor parallel(
            2, 1, 17, 4, {model::FeatureMode::All, 0}, 6, estimators, false);

        auto start = std::chrono::steady_clock::now();
        sequential.fit(features, target);
        sequential_fit.push_back(
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count());
        start = std::chrono::steady_clock::now();
        const auto sequential_predictions = sequential.predict(features);
        sequential_predict.push_back(
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count());

        start = std::chrono::steady_clock::now();
        parallel.fit(features, target);
        parallel_fit.push_back(
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count());
        start = std::chrono::steady_clock::now();
        const auto parallel_predictions = parallel.predict(features);
        parallel_predict.push_back(
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count());

        check(sequential_predictions == parallel_predictions,
              "timing comparison changed forest predictions");
    }

    const double sequential_fit_median = median(sequential_fit);
    const double parallel_fit_median = median(parallel_fit);
    const double sequential_predict_median = median(sequential_predict);
    const double parallel_predict_median = median(parallel_predict);
    std::cout << std::fixed << std::setprecision(3)
              << "Random forest timing (" << repeats << " runs, "
              << rows << " rows, " << estimators << " trees):\n"
              << "  fit:     n_jobs=1 " << sequential_fit_median
              << " ms; n_jobs=4 " << parallel_fit_median << " ms; speedup "
              << sequential_fit_median / parallel_fit_median << "x\n"
              << "  predict: n_jobs=1 " << sequential_predict_median
              << " ms; n_jobs=4 " << parallel_predict_median << " ms; speedup "
              << sequential_predict_median / parallel_predict_median << "x\n";
}

void test_classifier_probabilities_and_classes()
{
    const ds::Matrix features = make_matrix();
    const std::vector<double> target{10.0, 10.0, 10.0, 10.0,
                                     20.0, 20.0, 20.0, 20.0};
    model::RandomForestClassifier forest(
        2, 1, 23, 2, {model::FeatureMode::Sqrt, 0}, 3, 9, false);
    forest.fit(features, target);

    const auto classes = forest.classes();
    check(classes.size() == 2 && classes[0] == 10.0 && classes[1] == 20.0,
          "forest classifier must expose sorted classes");
    const auto predictions = forest.predict(features);
    for (std::size_t i = 0; i < predictions.size(); ++i)
        check_close(predictions[i], target[i],
                    "forest classifier returned a wrong prediction");

    const ds::Matrix probabilities = forest.predict_proba(features);
    check(probabilities.rows() == features.rows() &&
              probabilities.cols() == classes.size(),
          "forest probabilities have an invalid shape");
    for (std::size_t i = 0; i < probabilities.rows(); ++i)
    {
        double sum = 0.0;
        for (std::size_t j = 0; j < probabilities.cols(); ++j)
        {
            check(probabilities(i, j) >= 0.0,
                  "forest probabilities must be non-negative");
            sum += probabilities(i, j);
        }
        check_close(sum, 1.0, "forest probabilities must sum to one");
    }
}

void test_parameter_validation_and_fit_order()
{
    const ds::Matrix features = make_matrix();
    const std::vector<double> target(8, 1.0);
    check_throws<exc::invalid_model_params>(
        [&] {
            model::RandomForestRegressor invalid(
                2, 1, 1, 1, {}, 3, 0);
        },
        "zero estimators must be rejected");
    check_throws<exc::invalid_model_params>(
        [&] {
            model::RandomForestRegressor invalid(
                2, 1, 1, 1, {}, 3, 2, false, 1);
        },
        "max_samples without bootstrap must be rejected");
    model::RandomForestRegressor forest(
        2, 1, 1, 1, {}, 3, 2);
    check_throws<exc::predict_before_fit>(
        [&] { (void)forest.predict(features); },
        "predict before fit must be rejected");
    check_throws<exc::invalid_target>(
        [&] { forest.fit(features, std::span<const double>(target).subspan(1)); },
        "target with a wrong length must be rejected");
}
} // namespace

int main()
{
    try
    {
        test_regressor_and_parallel_consistency();
        test_parallel_timing();
        test_classifier_probabilities_and_classes();
        test_parameter_validation_and_fit_order();
    }
    catch (const TestFailure& failure)
    {
        std::cerr << "FAIL: " << failure.what() << '\n';
        return 1;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return 1;
    }

    std::cout << "All random forest tests passed.\n";
    return 0;
}
