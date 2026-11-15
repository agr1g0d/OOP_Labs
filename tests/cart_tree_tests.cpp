#include "exc.h"
#include "matrix.h"
#include "tree.h"

#include <cmath>
#include <iostream>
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

ds::Matrix make_matrix(std::size_t rows, std::size_t cols,
                       std::vector<double> data,
                       ds::Layout layout = ds::Layout::RowMajor)
{
    check(data.size() == rows * cols, "invalid test matrix data");
    std::vector<std::string> features(cols);
    for (std::size_t j = 0; j < cols; ++j)
        features[j] = "feature_" + std::to_string(j);
    return {rows, cols, std::move(features), std::move(data), layout};
}

void test_regression_tree_and_depth()
{
    const ds::Matrix features = make_matrix(
        6, 1, {0.0, 1.0, 2.0, 3.0, 4.0, 5.0});
    const std::vector<double> target{0.0, 0.0, 10.0, 10.0, 20.0, 20.0};

    model::CartRegressor tree(2, 1, 2);
    tree.fit(features, target);
    const auto predictions = tree.predict(features);
    check(predictions.size() == target.size(), "tree returned wrong prediction count");
    for (std::size_t i = 0; i < predictions.size(); ++i)
        check_close(predictions[i], target[i],
                    "grown regression tree routed an object to the wrong leaf");

    model::CartRegressor stump(2, 1, 0);
    stump.fit(features, target);
    const auto stump_predictions = stump.predict(features);
    for (const double prediction : stump_predictions)
        check_close(prediction, 10.0,
                    "max_depth=0 must create one leaf with the global mean");
}

void test_classifier_probabilities_and_classes()
{
    const ds::Matrix features = make_matrix(
        6, 1, {0.0, 1.0, 2.0, 3.0, 4.0, 5.0});
    const std::vector<double> target{10.0, 10.0, 42.0, 42.0, 100.0, 100.0};

    model::CartClassifier tree(2, 1, 2);
    check_throws<exc::predict_before_fit>(
        [&] { (void)tree.classes(); },
        "classes before fit must be rejected");

    tree.fit(features, target);
    const auto classes = tree.classes();
    check(classes.size() == 3, "classifier returned wrong class count");
    check(classes[0] == 10.0 && classes[1] == 42.0 && classes[2] == 100.0,
          "classifier classes must be sorted");

    const auto predictions = tree.predict(features);
    for (std::size_t i = 0; i < predictions.size(); ++i)
        check_close(predictions[i], target[i],
                    "classifier routed an object to the wrong leaf");

    const ds::Matrix probabilities = tree.predict_proba(features);
    check(probabilities.rows() == features.rows(),
          "predict_proba must have one row per input object");
    check(probabilities.cols() == classes.size(),
          "predict_proba columns must match classes");
    for (std::size_t i = 0; i < probabilities.rows(); ++i)
    {
        double sum = 0.0;
        for (std::size_t j = 0; j < probabilities.cols(); ++j)
        {
            check(probabilities(i, j) >= 0.0,
                  "class probabilities must be non-negative");
            sum += probabilities(i, j);
        }
        check_close(sum, 1.0, "class probabilities must sum to one");
    }
}

void test_single_object_and_errors()
{
    const ds::Matrix one_object = make_matrix(1, 1, {3.0});
    const std::vector<double> target{7.0};
    model::CartRegressor tree(2, 1, 3);
    tree.fit(one_object, target);
    check_close(tree.predict(one_object).front(), 7.0,
                "one-object training must produce a valid leaf");

    check_throws<exc::invalid_train_sample>(
        [&] {
            model::CartRegressor invalid(2, 1, 2);
            const std::vector<double> invalid_target{1.0, 2.0};
            invalid.fit(make_matrix(2, 0, {}), invalid_target);
        },
        "zero-feature training data must be rejected");
    check_throws<exc::invalid_prediction_sample>(
        [&] {
            (void)tree.predict(make_matrix(1, 2, {3.0, 4.0}));
        },
        "prediction with a wrong feature count must be rejected");
}

void test_feature_subset()
{
    const ds::Matrix features = make_matrix(
        4, 2, {0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0});
    const std::vector<double> target{0.0, 0.0, 1.0, 1.0};
    const std::vector<std::size_t> object_ids{0, 1, 2, 3};
    const std::vector<std::size_t> forbidden_feature{0};
    const std::vector<std::size_t> allowed_feature{1};
    model::SplitFinder finder;

    const auto forbidden_result = finder.find_best(
        features, target, object_ids, forbidden_feature,
        model::SplitCriterion::Gini, 1);
    check(!forbidden_result.has_value(),
          "split finder must not use a forbidden feature");

    const auto allowed_result = finder.find_best(
        features, target, object_ids, allowed_feature,
        model::SplitCriterion::Gini, 1);
    check(allowed_result.has_value() && allowed_result->feature == 1,
          "split finder must use the supplied feature subset");
}
} // namespace

int main()
{
    try
    {
        test_regression_tree_and_depth();
        test_classifier_probabilities_and_classes();
        test_single_object_and_errors();
        test_feature_subset();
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

    std::cout << "All CART tree tests passed.\n";
    return 0;
}
