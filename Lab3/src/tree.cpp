#include "tree.h"
#include "slice.h"
#include "exc.h"
#include <numeric>
#include <map>
#include <algorithm>
#include <cmath>

namespace model
{


CartTree::CartTree(
        std::size_t min_sample_split,
        std::size_t min_sample_leaf,
        std::size_t max_depth,
        FeatureSearchParams feature_search,
        std::uint32_t random_state
) : max_depth(max_depth),
    min_sample_split(min_sample_split), 
    min_sample_leaf(min_sample_leaf),
    feature_search(feature_search),
    random_state(random_state)
{
    if (min_sample_split < 2)
        throw exc::split_error("min_samples_split must be equal/greater than 2.");
    if (min_sample_leaf == 0)
        throw exc::split_error("min_samples_leaf must be positive value.");
    if (feature_search.mode == FeatureMode::Count 
        && feature_search.count < 1)
        throw exc::invalid_model_params("Count of features must be positive value.");
}


std::unique_ptr<Child> CartTree::try_split(
        std::span<std::size_t> obj_ids,
        std::span<std::size_t> feat_ids,
        std::size_t depth
    )
{
    if (depth == 0 || obj_ids.size() < min_sample_split)
        return std::make_unique<Child>(grow_leaf(obj_ids));

    std::optional<Split> split_attempt = split_finder.find_best
    (
        train_X, train_y, obj_ids, feat_ids, criterion, min_sample_leaf
    );
    
    if (!split_attempt.has_value())
        return std::make_unique<Child>(grow_leaf(obj_ids));

    Node node;
    node.split = split_attempt.value();

    std::vector<std::size_t> left_ids, right_ids;
    for (std::size_t i : obj_ids)
        if (train_X(i, node.split.feature) <= node.split.threshold)
            left_ids.push_back(i);
        else
            right_ids.push_back(i);

    node.left = try_split(left_ids, feat_ids, depth-1);
    node.right = try_split(right_ids, feat_ids, depth-1);

    return std::make_unique<Child>(std::move(node));
}

std::unique_ptr<Child> CartTree::try_split_for_features(
        std::span<std::size_t> obj_ids,
        std::span<std::size_t> feat_ids,
        std::span<const std::size_t> counts,
        std::size_t depth,
        std::mt19937& gen
    )
{
    if (depth == 0 || obj_ids.size() < min_sample_split)
        return std::make_unique<Child>(grow_leaf(obj_ids, counts));
    
    std::shuffle(feat_ids.begin(), feat_ids.end(), gen);
    std::size_t limit;
    switch (feature_search.mode)
    {
        case FeatureMode::All:
            limit = feat_ids.size(); break;
        case FeatureMode::Sqrt:
            limit = std::max(
                static_cast<std::size_t>(sqrt(feat_ids.size())),
                1ul
            );  break;
        case FeatureMode::Count:
            limit = feature_search.count; break;
        default:
            throw std::invalid_argument("Unsupported FeatureMode.");
    }
    if (limit == 0)
        return std::make_unique<Child>(grow_leaf(obj_ids, counts));
    std::span<std::size_t> feat_mask(feat_ids.begin(), limit);
    
    std::optional<Split> split_attempt = split_finder
        .find_until_variable(
            train_X, train_y, obj_ids, feat_ids, 
            feat_mask, criterion, min_sample_leaf, 
            counts, feature_search.mode != FeatureMode::All
    );

    if (!split_attempt.has_value())
        return std::make_unique<Child>(grow_leaf(obj_ids, counts));

    
    Node node;
    node.split = split_attempt.value();

    std::vector<std::size_t> left_ids, right_ids;
    for (std::size_t i : obj_ids)
        if (train_X(i, node.split.feature) <= node.split.threshold)
            left_ids.push_back(i);
        else
            right_ids.push_back(i);

    node.left = try_split_for_features(
        left_ids, feat_ids, counts, depth-1, gen
    );
    node.right = try_split_for_features(
        right_ids, feat_ids, counts, depth-1, gen
    );

    return std::make_unique<Child>(std::move(node));
    
}

CartRegressor::CartRegressor(
    std::size_t min_sample_split,
    std::size_t min_sample_leaf,
    std::size_t max_depth,
        FeatureSearchParams feature_search,
        std::uint32_t random_state
) : CartTree(min_sample_split,min_sample_leaf,
        max_depth, feature_search, random_state)
{ criterion = SplitCriterion::Variance; }


CartClassifier::CartClassifier(
    std::size_t min_sample_split,
    std::size_t min_sample_leaf,
    std::size_t max_depth,
        FeatureSearchParams feature_search,
        std::uint32_t random_state
) : CartTree(min_sample_split,min_sample_leaf,
        max_depth, feature_search, random_state)
{ criterion = SplitCriterion::Gini; }

Leaf CartRegressor::grow_leaf(
    std::span<const std::size_t> obj_ids
) const noexcept
{
    double mean = 0;
    for (std::size_t i : obj_ids)
        mean += train_y[i];
    mean /= obj_ids.size();
    return mean;
}
Leaf CartRegressor::grow_leaf(
    std::span<const std::size_t> obj_ids,
    std::span<const std::size_t> counts
) const noexcept
{
    double mean = 0;
    std::size_t w = 0;
    for (std::size_t i : obj_ids)
    {
        mean += train_y[i] * counts[i];
        w += counts[i];
    }
    mean /= w;
    return mean;
}

Leaf CartClassifier::grow_leaf(
    std::span<const std::size_t> obj_ids
) const noexcept
{
    std::vector<double> probs(_classes.size(), 0.0);
    
    for (std::size_t i : obj_ids)
        for (std::size_t c = 0; c < _classes.size(); ++c)
            if (train_y[i] == _classes[c])
                probs[c] += 1.0;
    for (double& p : probs)
        p /= obj_ids.size();
    return probs;
}
Leaf CartClassifier::grow_leaf(
    std::span<const std::size_t> obj_ids,
    std::span<const std::size_t> counts
) const noexcept
{
    std::vector<double> probs(_classes.size(), 0.0);
    std::size_t w = 0;
    for (std::size_t i : obj_ids)
    {
        for (std::size_t c = 0; c < _classes.size(); ++c)
            if (train_y[i] == _classes[c])
                probs[c] += counts[i];
        w += counts[i];
    }
    for (double& p : probs)
        p /= w;
    return probs;
}



void CartRegressor::fit(
    const ds::Matrix& X,
    std::span<const double> y
)
{
    train_y.clear();

    if (X.rows() == 0)
        throw exc::invalid_train_sample("Train sample is empty.");
    if (X.cols() == 0)
        throw exc::invalid_train_sample("Train sample has no features");
    if (X.rows()  != y.size()) 
        throw exc::invalid_target("Target column is greater/less than features.");
    
    train_X = X;
    train_y.reserve(y.size());
    for (const auto& t : y)
        train_y.emplace_back(t);

    std::vector<std::size_t> obj_ids(train_X.rows()); 
    std::vector<std::size_t> feat_ids(train_X.cols());
    std::iota(obj_ids.begin(), obj_ids.end(), 0);
    std::iota(feat_ids.begin(), feat_ids.end(), 0);

    root = try_split(obj_ids, feat_ids, max_depth);
}

void CartClassifier::fit(
    const ds::Matrix& X,
    std::span<const double> y
)
{
    train_y.clear();
    _classes.clear();
    
    if (X.rows() == 0)
        throw exc::invalid_train_sample("Train sample is empty.");
    if (X.cols() == 0)
        throw exc::invalid_train_sample("Train sample has no features");
    if (X.rows()  != y.size()) 
        throw exc::invalid_target("Target column is greater/less than features.");
    
    train_X = X;
    train_y.reserve(y.size());
    for (const auto& t : y)
        train_y.emplace_back(t);
    
    for (double c : train_y)
        if (std::find(_classes.begin(), _classes.end(), c) 
                ==  _classes.end())
            _classes.push_back(c);
    std::sort(_classes.begin(), _classes.end());

    std::vector<std::size_t> obj_ids(train_X.rows()); 
    std::vector<std::size_t> feat_ids(train_X.cols());
    std::iota(obj_ids.begin(), obj_ids.end(), 0);
    std::iota(feat_ids.begin(), feat_ids.end(), 0);

    root = try_split(obj_ids, feat_ids, max_depth);
}

void CartRegressor::fit_with_counts(
        const ds::Matrix& X,
        std::span<const double> y,
        std::span<const std::size_t> counts
    )
{
    train_y.clear();
    
    if (X.rows() == 0)
        throw exc::invalid_train_sample("Train sample is empty.");
    if (X.cols() == 0)
        throw exc::invalid_train_sample("Train sample has no features");
    if (X.rows() != y.size()) 
        throw exc::invalid_target("Target column is greater/less than features.");
    if (X.rows() != counts.size())
        throw exc::invalid_train_sample("Counts is incompotable with X.");
    if (feature_search.mode == FeatureMode::Count
            && X.cols() < feature_search.count)
        throw exc::invalid_model_params("Features count must be less than X.rows().");
    bool __has_pos = false;
    for (std::size_t c : counts)
        if (c > 0) __has_pos = true;
    if (!__has_pos)
        throw exc::invalid_model_params("At least one positive count is needed.");

    train_X = X;
    train_y.reserve(y.size());
    for (const auto& t : y)
        train_y.emplace_back(t);

    std::vector<std::size_t> obj_ids;
    obj_ids.reserve(X.rows());
    for (std::size_t i = 0; i < counts.size(); ++i)
        if (counts[i] > 0)
            obj_ids.push_back(i);
    std::mt19937 gen(random_state);
    std::vector<std::size_t> feat_ids(X.cols());
    std::iota(feat_ids.begin(), feat_ids.end(), 0);
    
    root = try_split_for_features(
        obj_ids, feat_ids, counts, max_depth, gen
    );
}

void CartClassifier::fit_with_counts(
        const ds::Matrix& X,
        std::span<const double> y,
        std::span<const std::size_t> counts
    )
{
    train_y.clear();
    _classes.clear();
    
    if (X.rows() == 0)
        throw exc::invalid_train_sample("Train sample is empty.");
    if (X.cols() == 0)
        throw exc::invalid_train_sample("Train sample has no features");
    if (X.rows() != y.size()) 
        throw exc::invalid_target("Target column is greater/less than features.");
    if (X.rows() != counts.size())
        throw exc::invalid_train_sample("Counts is incompotable with X.");
    if (feature_search.mode == FeatureMode::Count
            && X.cols() < feature_search.count)
        throw exc::invalid_model_params("Features count must be less than X.rows().");
    bool __has_pos = false;
    for (std::size_t c : counts)
        if (c > 0) __has_pos = true;
    if (!__has_pos)
        throw exc::invalid_model_params("At least one positive count is needed.");

    train_X = X;
    train_y.reserve(y.size());
    for (const auto& t : y)
        train_y.emplace_back(t);
    for (double c : train_y)
        if (std::find(_classes.begin(), _classes.end(), c) 
                ==  _classes.end())
            _classes.push_back(c);
    std::sort(_classes.begin(), _classes.end());

    std::vector<std::size_t> obj_ids;
    obj_ids.reserve(X.rows());
    for (std::size_t i = 0; i < counts.size(); ++i)
        if (counts[i] > 0)
            obj_ids.push_back(i);
    std::mt19937 gen(random_state);
    std::vector<std::size_t> feat_ids(X.cols());
    std::iota(feat_ids.begin(), feat_ids.end(), 0);
    
    root = try_split_for_features(
        obj_ids, feat_ids, counts, max_depth, gen
    );
}


std::vector<double> CartRegressor::predict(
    const ds::Matrix& X
) const
{
    if (train_y.empty())
        throw exc::predict_before_fit("Predict method was called before fit.");
    if (X.cols() != train_X.cols())
        throw exc::invalid_prediction_sample("Prediction sample is incompitable with train sample.");
    
    std::vector<double> y;
    y.reserve(X.rows());

    for (std::size_t i = 0; i < X.rows(); ++i)
    {
        ds::MatrixSlice row = X(i, std::nullopt);
        if (std::holds_alternative<Node>(*root))
        {
            Node* node = &std::get<Node>(*root);
            Split split = node->split;
            while (1)
            {
                if (row(split.feature) <= split.threshold)
                {
                    if (std::holds_alternative<Node>(
                        *node->left
                    ))
                    {
                        node = &std::get<Node>(*node->left);
                        split = node->split;
                        continue;
                    }
                    y.push_back(
                        std::get<double>(
                            std::get<Leaf>(*node->left)
                        )
                    ); break;
                } else
                {
                    if (std::holds_alternative<Node>(
                        *node->right
                    ))
                    {
                        node = &std::get<Node>(*node->right);
                        split = node->split;
                        continue;
                    }
                    y.push_back(
                        std::get<double>(
                            std::get<Leaf>(*node->right)
                        )
                    ); break;
                }
            }
        } else
        {
            y.push_back(
                std::get<double>(
                    std::get<Leaf>(*root)
                )
            );
        }
    }
    return y;
}

std::span<const double> CartClassifier::classes() const
{
    if (_classes.empty())
        throw exc::predict_before_fit("Classses() before fit.");
    return _classes;
}

ds::Matrix CartClassifier::predict_proba(const ds::Matrix& X) const
{
    if (train_y.empty())
        throw exc::predict_before_fit("Predict method was called before fit.");
    if (X.cols() != train_X.cols())
        throw exc::invalid_prediction_sample("Prediction sample is incompitable with train sample.");
    std::vector<double> y_probs;
    y_probs.reserve(X.rows() * _classes.size());

    for (std::size_t i = 0; i < X.rows(); ++i)
    {
        ds::MatrixSlice row = X(i, std::nullopt);
        std::vector<double> probs;
        if (std::holds_alternative<Node>(*root))
        {
            Node* node = &std::get<Node>(*root);
            Split split = node->split;
            while (1)
            {
                if (row(split.feature) <= split.threshold)
                {
                    if (std::holds_alternative<Node>(
                        *node->left
                    ))
                    {
                        node = &std::get<Node>(*node->left);
                        split = node->split;
                        continue;
                    }
                
                    probs =  std::get<std::vector<double>>(
                        std::get<Leaf>(*node->left)
                    ); break;

                } else
                {
                    if (std::holds_alternative<Node>(
                        *node->right
                    ))
                    {
                        node = &std::get<Node>(*node->right);
                        split = node->split;
                        continue;
                    }
                    probs = std::get<std::vector<double>>(
                        std::get<Leaf>(*node->right)
                    ); break;
                }
            }
        } else
        {
            probs = std::get<std::vector<double>>(
                std::get<Leaf>(*root)
            );
        }
        y_probs.insert(y_probs.end(), probs.begin(), probs.end());
    }

    return ds::Matrix(
        X.rows(), 
        _classes.size(),
        std::vector<std::string>(_classes.size(), ""),
        y_probs
    );
}

std::vector<double> CartClassifier::predict( 
    const ds::Matrix& X
) const
{
    if (train_y.empty())
        throw exc::predict_before_fit("Predict method was called before fit.");
    if (X.cols() != train_X.cols())
        throw exc::invalid_prediction_sample("Prediction sample is incompitable with train sample.");
    std::vector<double> y;
    y.reserve(X.rows());

    for (std::size_t i = 0; i < X.rows(); ++i)
    {
        ds::MatrixSlice row = X(i, std::nullopt);
        std::vector<double> probs;
        if (std::holds_alternative<Node>(*root))
        {
            Node* node = &std::get<Node>(*root);
            Split split = node->split;
            while (1)
            {
                if (row(split.feature) <= split.threshold)
                {
                    if (std::holds_alternative<Node>(
                        *node->left
                    ))
                    {
                        node = &std::get<Node>(*node->left);
                        split = node->split;
                        continue;
                    }
                
                    probs =  std::get<std::vector<double>>(
                        std::get<Leaf>(*node->left)
                    ); break;

                } else
                {
                    if (std::holds_alternative<Node>(
                        *node->right
                    ))
                    {
                        node = &std::get<Node>(*node->right);
                        split = node->split;
                        continue;
                    }
                    probs = std::get<std::vector<double>>(
                        std::get<Leaf>(*node->right)
                    ); break;
                }
            }
        } else
        {
            probs = std::get<std::vector<double>>(
                std::get<Leaf>(*root)
            );
        }
        std::size_t max_i = 0;
        for (std::size_t i = 1; i < probs.size(); ++i)
            if (probs[i] > probs[max_i])            
                max_i = i;
        y.push_back(_classes[max_i]);
    }
    return y;
}

}