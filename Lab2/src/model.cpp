#include <queue>
#include <unordered_map>
#include <memory>
#include <numeric>
#include <algorithm>
#include <cmath>
#include "model.h"
#include "exc.h"

namespace model
{

Agregates::Agregates(
    std::span<const double> target,
    std::span<const std::size_t> ids 
) : target(target), ids(ids)
{
    m = ids.size();
    m_L = 0;
}
AgregatesVariance::AgregatesVariance(
    std::span<const double> target,
    std::span<const std::size_t> ids 
) : Agregates(target, ids)
{
    S = 0;
    for (auto i : ids)
    {
        double d = target[i];
        S += d;
    }
}
AgregatesGini::AgregatesGini(
    std::span<const double> target,
    std::span<const std::size_t> ids 
) : Agregates(target, ids)
{
    A = 0.0;
    for (auto i : ids)
        ++nc[target[i]];
    for (auto [c, n] : nc)
        A += n*n;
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
    S_L += target[i];
    m_L++;
}
void AgregatesGini::move(std::size_t i)
{
    double c = target[i];
    A_L += 1.0 + 2.0*nc_L[c];
    nc_L[c]++;
    m_L++;
}
double AgregatesVariance::score() const
{
    double S_R = S - S_L;
    std::size_t m_R = m - m_L;
    return S_L*S_L/m_L + S_R*S_R/m_R;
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
        A_R += difference * difference;
    }
    return A_L/m_L + A_R/m_R;
}

std::optional<Split> SplitFinder::find_best(
        const ds::Matrix& X,
        std::span<const double> y,
        std::span<const std::size_t> object_ids,
        std::span<const std::size_t> feature_ids,
        SplitCriterion criterion,
        std::size_t min_samples_leaf
    ) const
{
    if (min_samples_leaf > y.size() / 2
            || object_ids.size() < 2)
        return std::nullopt;

    double __val = y[object_ids[0]]; // check y
    for (std::size_t i : object_ids)
        if (y[i] != __val)
        {
            __val = y[i]; break;
        }
    if (__val == y[object_ids[0]])
        return std::nullopt;


    std::unique_ptr<Agregates> agr;
    switch (criterion)
    {
        case SplitCriterion::Variance:
            agr = std::make_unique<AgregatesVariance>(y, object_ids);
            break;
        case SplitCriterion::Gini: 
            agr = std::make_unique<AgregatesGini>(y, object_ids);
            break;
    }
    Split split = {0, 0.0, -1.0};

    std::vector<size_t> order(object_ids.begin(), object_ids.end()); 

    for (std::size_t j : feature_ids)
    {
        std::sort(order.begin(), order.end(),
        [&X, j] (std::size_t l, std::size_t r)
        { return X(l,j) < X(r,j); });
        agr->reset();
        for (std::size_t p = 0; p < order.size() - 1; ++p)
        {
            std::size_t i = order[p];
            agr->move(i);
            if (X(order[p],j)
                    == X(order[p+1],j))
                continue;
            if (agr->m_L < min_samples_leaf )
                continue;
            if ((agr->m - agr->m_L) < min_samples_leaf)
                break;
            double score = agr->score();
            if (!std::isfinite(score))
                throw std::runtime_error("Infinite/NaN score.");
            if (score > split.score)
            {
                split.score = score;
                split.feature = j;
                split.threshold = std::midpoint(
                    X(order[p],j),
                    X(order[p+1],j)
                );
                if (split.threshold == X(order[p+1],j))
                    split.threshold = X(order[p],j);
            } // if scores are equal we choose the one with the least j
        }
    }
    if (split.score == -1.0)
        return std::nullopt; 

    return split;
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