#include <queue>
#include <unordered_map>
#include <numeric>
#include <algorithm>
#include <cmath>
#include "model.h"
#include "exc.h"

namespace model
{

Agregates::Agregates(
    std::span<const double> target,
    std::span<const std::size_t> ids,
    std::span<const std::size_t> counts
) : target(target), ids(ids), counts(counts)
{
    m = 0;
    for (std::size_t i : ids) m += counts[i];
    m_L = 0;
}
AgregatesVariance::AgregatesVariance(
    std::span<const double> target,
    std::span<const std::size_t> ids,
    std::span<const std::size_t> counts
) : Agregates(target, ids, counts)
{
    S = 0;
    for (auto i : ids)
    {
        double d = target[i] * counts[i];
        S += d;
    }
}
AgregatesGini::AgregatesGini(
    std::span<const double> target,
    std::span<const std::size_t> ids,
    std::span<const std::size_t> counts  
) : Agregates(target, ids, counts)
{
    A = 0.0;
    for (auto i : ids)
        nc[target[i]] += counts[i];
    for (auto [c, n] : nc)
        A += std::pow(n,2);
}
void AgregatesVariance::reset()
{
    S_L = 0;
    m_L = 0;
}
void AgregatesGini::reset()
{
    for (auto& [c, n] : nc_L)
        n = 0;
    A_L = 0.0;
    m_L = 0;
}
void AgregatesVariance::move(std::size_t i)
{
    S_L += target[i] * counts[i];
    m_L += counts[i];
}
void AgregatesGini::move(std::size_t i)
{
    double c = target[i];
    std::size_t w = counts[i];
    A_L += std::pow(w, 2) + 2.0 * w * nc_L[c];
    nc_L[c] += w;
    m_L += w;
}
double AgregatesVariance::score() const
{
    double S_R = S - S_L;
    std::size_t m_R = m - m_L;
    return std::pow(S_L, 2)/m_L + std::pow(S_R, 2)/m_R;
}
double AgregatesGini::score() const
{
    double A_R = 0.0;
    std::size_t m_R = m - m_L;
    for (auto [c, n] : nc)
    {
        const auto left_count = nc_L.find(c);
        const std::size_t n_L =
            left_count == nc_L.end() ? 0 : left_count->second;
        const double difference = static_cast<double>(n) - n_L;
        A_R += std::pow(difference, 2);
    }
    return A_L/m_L + A_R/m_R;
}

std::optional<Split> SplitFinder::find_best(
        const ds::Matrix& X,
        std::span<const double> y,
        std::span<const std::size_t> object_ids,
        std::span<const std::size_t> feature_ids,
        SplitCriterion criterion,
        std::size_t min_samples_leaf,
        std::span<const std::size_t> counts
    ) const
{
    if (min_samples_leaf > y.size() / 2
            || object_ids.size() < 2)
        return std::nullopt;

    std::vector<std::size_t> __c(X.rows(),1);
    if (counts.empty())
        counts = __c;
    else if (counts.size() != X.rows())
        throw exc::invalid_model_params("Counts is incompatible with X.");
    else __c.clear();

    double __val = y[object_ids[0]]; // check y
    for (std::size_t i : object_ids)
        if (y[i] != __val)
        {
            __val = y[i]; break;
        }
    if (__val == y[object_ids[0]])
        return std::nullopt;

    std::shared_ptr<Agregates> agr;
    switch (criterion)
    {
        case SplitCriterion::Variance:
            agr = std::make_shared<AgregatesVariance>(y, object_ids, counts);
            break;
        case SplitCriterion::Gini: 
            agr = std::make_shared<AgregatesGini>(y, object_ids, counts);
            break;
    }
    FeatureSplitResult result = {true, std::nullopt};
    std::vector<size_t> order(object_ids.begin(), object_ids.end()); 

    for (std::size_t j : feature_ids)
    {
        FeatureSplitResult current = find_for_feature(
            X, order, j, min_samples_leaf, agr
        );
        if (!current.best.has_value())
            continue;
        else if (!result.best.has_value())
        {
            result = current;
            continue;
        }
        if (current.best.value().score > 
                result.best.value().score)
            result = current;
    }
    
    return result.best;
}

std::optional<Split> SplitFinder::find_until_variable(
        const ds::Matrix& X,
        std::span<const double> y,
        std::span<std::size_t> obj_ids,
        std::span<std::size_t> feat_ids,
        std::span<std::size_t> feat_mask,
        SplitCriterion criterion,
        std::size_t min_sample_leaf,
        std::span<const std::size_t> counts,
        bool strict_stop
    ) const
{
    std::shared_ptr<Agregates> agr;
    switch (criterion)
    {
        case SplitCriterion::Variance:
            agr = std::make_shared<AgregatesVariance>(y, obj_ids, counts);
            break;
        case SplitCriterion::Gini: 
            agr = std::make_shared<AgregatesGini>(y, obj_ids, counts);
            break;
    }

    FeatureSplitResult result = {true, std::nullopt};

    for (std::size_t j : feat_mask)
    {
        FeatureSplitResult res_j  = find_for_feature(
            X, obj_ids, j, min_sample_leaf, agr
        );
        if (result.is_constant && !res_j.is_constant)
                result.is_constant = false;
        if (!res_j.best.has_value())
            continue;
        if (!result.best.has_value())
            result.best = {j, 0.0, 0.0};
        Split& best = result.best.value();
        const Split& split = res_j.best.value();
        if (split.score > best.score)
            best = split;
    }
    if (strict_stop && result.is_constant)
    {
        feat_mask = std::span<std::size_t>(
            feat_mask.end(), feat_ids.end()
        );
        for (std::size_t j : feat_mask)
        {
            FeatureSplitResult res_j = 
                find_for_feature(
                    X, obj_ids, j, min_sample_leaf, agr
            );
            if (!res_j.is_constant)
            {
                result = res_j;
                break;
            }
        }
    }
    return result.best;
}

FeatureSplitResult SplitFinder::find_for_feature(
        const ds::Matrix& X,
        std::span<std::size_t> order,
        std::size_t feature,
        std::size_t min_samples_leaf,
        std::shared_ptr<Agregates> agr
    ) const
{
    std::sort(order.begin(), order.end(),
        [&X, feature] (std::size_t l, std::size_t r)
        { return X(l,feature) < X(r,feature); });
    agr->reset();

    FeatureSplitResult result = {true, std::nullopt};

    for (std::size_t p = 0; p < order.size() - 1; ++p)
    {
        std::size_t i = order[p];
        agr->move(i);
        if (X(order[p],feature)
                == X(order[p+1],feature))
            continue;
        result.is_constant = false;
        if (agr->m_L < min_samples_leaf )
            continue;
        if ((agr->m - agr->m_L) < min_samples_leaf)
            break;
        double score = agr->score();
        if (!std::isfinite(score))
            throw std::runtime_error("Infinite/NaN score.");
        if(!result.best.has_value())
            result.best = {feature, 0.0, 0.0};
        Split& split = result.best.value();
        if (score > split.score)
        {
            split.score = score;
            split.feature = feature;
            split.threshold = std::midpoint(
                X(order[p],feature),
                X(order[p+1],feature)
            );
            if (split.threshold == X(order[p+1],feature))
                split.threshold =  X(order[p],feature);
        } // if scores are equal we choose the one with the least j
    }

    return result;
}


DecisionStump::DecisionStump(SplitCriterion criterion, 
        std::size_t min_samples_leaf)
    : criterion(criterion), min_samples_leaf(min_samples_leaf)
    {
        if (min_samples_leaf < 1)
            throw exc::split_error(
                "Sample leaf cant be less than one."
            );
    }

void DecisionStump::fit(const ds::Matrix& X,
        std::span<const double> y)
{
    if (X.rows() == 0)
        throw exc::invalid_train_sample("Train sample is empty.");
    if (X.rows() == 1)
        throw exc::invalid_train_sample("Train sample has only one object. Split is impossible.");
    if (X.rows()  != y.size()) 
        throw exc::invalid_target("Target column is greater/less than features.");
    
    train_X = X;
    if (!train_y.empty())
        train_y.clear();
    train_y.reserve(y.size());
    for (const auto& t : y)
        train_y.emplace_back(t);

    std::vector<std::size_t> obj_ids(train_X.rows()); 
    std::vector<std::size_t> feat_ids(train_X.cols());
    std::iota(obj_ids.begin(), obj_ids.end(), 0);
    std::iota(feat_ids.begin(), feat_ids.end(), 0);

    SplitFinder finder;
    std::optional<Split> split_attempt = 
        finder.find_best(train_X, train_y, obj_ids, feat_ids, 
                criterion, min_samples_leaf);
    if (!split_attempt.has_value())
        throw exc::split_error("Cannot split train sample.");
    split = split_attempt.value();

    std::sort(obj_ids.begin(), obj_ids.end(),
    [this](std::size_t l, std::size_t r)
    {
        return 
            this->train_X(l, split.feature)
            < this->train_X(r, split.feature);
    });
    left_prediction = right_prediction = 0;

    switch (criterion)
    {
        case SplitCriterion::Variance:
        {
            std::size_t p = 0;
            for (;train_X(obj_ids[p], split.feature) 
                    <= split.threshold; ++p)
                left_prediction += train_y[obj_ids[p]];
            left_prediction /= p;
            std::size_t q = p;
            for (;q != obj_ids.size(); ++q)
                right_prediction += train_y[obj_ids[q]];
            right_prediction /= (q-p);

            break;
        }
        case SplitCriterion::Gini: 
        {
            std::unordered_map<double, std::size_t> voting;
            std::size_t p = 0;
            for (;train_X(obj_ids[p], split.feature) 
                    <= split.threshold; ++p)
            {
                double c = train_y[obj_ids[p]];
                ++voting[c];
            }
            left_prediction = voting.begin()->first;
            for (auto [c, vote] : voting)
                if (vote > voting[left_prediction])
                    left_prediction = c;
            for (auto [c, vote] : voting)  // if some cat has save votes we choose the one with the least cat code
                if (vote == voting[left_prediction] && c < left_prediction)
                    left_prediction = c;
            voting.clear();
            std::size_t q = p;
            for (;q != obj_ids.size(); ++q)
            {
                double c = train_y[obj_ids[q]];
                ++voting[c];
            }
            right_prediction = voting.begin()->first;
            for (auto [c, vote] : voting)
                if (vote > voting[right_prediction])
                    right_prediction = c;
            for (auto [c, vote] : voting)  // if some cat has save votes we choose the one with the least cat code
                if (vote == voting[right_prediction] && c < right_prediction)
                    right_prediction = c;
            break;
        }
        default: throw
            std::invalid_argument("unsupported split criterion.");
    }
}

std::vector<double> DecisionStump::predict(
        const ds::Matrix& X
    ) const
{
    if (train_y.empty())
        throw exc::predict_before_fit("Predict method was called before fit.");
    if (X.cols() != train_X.cols())
        throw exc::invalid_prediction_sample("Prediction sample is incompitable with train sample.");

    std::vector<double> result;
    result.reserve(X.rows());

    for (std::size_t i = 0; i < X.rows(); ++i)
        if (X[i][split.feature] <= split.threshold)    
            result.push_back(left_prediction);
        else
            result.push_back(right_prediction);
    return result;
}

}