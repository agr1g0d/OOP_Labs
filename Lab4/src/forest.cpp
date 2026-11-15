#include "forest.h"
#include "exc.h"
#include <algorithm>
#include <exception>
#include <thread>

namespace model
{
namespace
{

template <typename Task>
void run_tasks(
        std::size_t task_count,
        std::size_t requested_workers,
        Task&& task
)
{
    std::vector<std::exception_ptr> errors(task_count);
    const std::size_t worker_count =
        std::min(task_count, requested_workers);

    auto worker = [&](std::size_t worker_id)
    {
        for (std::size_t task_id = worker_id;
             task_id < task_count;
             task_id += worker_count)
        {
            try
            {
                task(task_id);
            }
            catch (...)
            {
                errors[task_id] = std::current_exception();
            }
        }
    };

    if (worker_count == 1)
    {
        worker(0);
    }
    else
    {
        {
            std::vector<std::jthread> workers;
            workers.reserve(worker_count);
            for (std::size_t worker_id = 0;
                 worker_id < worker_count;
                 ++worker_id)
                workers.emplace_back(worker, worker_id);
        }
    }

    for (const auto& error : errors)
        if (error)
            std::rethrow_exception(error);
}

}
RandomForest::RandomForest(
        std::size_t min_samples_split,
        std::size_t min_samples_leaf,
        std::uint32_t random_state,
        std::size_t n_jobs,
        FeatureSearchParams fsp,
        std::size_t max_depth,
        std::size_t n_estimators,
        bool bootstrap,
        std::size_t max_samples
) : n_estimators(n_estimators), bootstrap(bootstrap),
    max_samples(max_samples), fsp(fsp), max_depth(max_depth),
    min_samples_split(min_samples_split),
    min_samples_leaf(min_samples_leaf), 
    random_state(random_state), n_jobs(n_jobs)
{
    if (n_estimators == 0)
        throw exc::invalid_model_params("invalid estimators count.");
    if (!bootstrap && max_samples)
        throw exc::invalid_model_params("given max_samples without bootstrap is bad.");
    if (fsp.mode == FeatureMode::Count && fsp.count == 0)
        throw exc::invalid_model_params("Feature count must be positive value.");
    if (min_samples_split < 2)
        throw exc::invalid_model_params("Samples split value count must be 2 or more.");
    if (min_samples_leaf == 0)
        throw exc::invalid_model_params("Min samples leaf must be positive value.");
    if (n_jobs == 0)
        throw exc::invalid_model_params("n_jobs must be positive value.");
}

RandomForestRegressor::RandomForestRegressor(
        std::size_t min_samples_split,
        std::size_t min_samples_leaf,
        std::uint32_t random_state,
        std::size_t n_jobs,
        FeatureSearchParams fsp,
        std::size_t max_depth,
        std::size_t n_estimators,
        bool bootstrap,
        std::size_t max_samples
) : RandomForest(min_samples_split, min_samples_leaf, 
    random_state, n_jobs, fsp, max_depth, n_estimators,
    bootstrap, max_samples) {}

RandomForestClassifier::RandomForestClassifier(
        std::size_t min_samples_split,
        std::size_t min_samples_leaf,
        std::uint32_t random_state,
        std::size_t n_jobs,
        FeatureSearchParams fsp,
        std::size_t max_depth,
        std::size_t n_estimators,
        bool bootstrap,
        std::size_t max_samples
) : RandomForest(min_samples_split, min_samples_leaf, 
    random_state, n_jobs, fsp, max_depth, n_estimators,
    bootstrap, max_samples) {}


void RandomForestRegressor::fit(
        const ds::Matrix& X,
        std::span<const double> y
    ) 
{
    _y.clear();
    _forest.clear();


    if (X.rows() == 0)
        throw exc::invalid_train_sample("Train sample is empty.");
    if (X.cols() == 0)
        throw exc::invalid_train_sample("Train sample has no features");
    if (X.rows() != y.size()) 
        throw exc::invalid_target("Target column is greater/less than features.");
    if (fsp.mode == FeatureMode::Count
            && X.cols() < fsp.count)
        throw exc::invalid_model_params("Features count must be less than X.rows().");
    if (max_samples > X.rows())
        throw exc::invalid_model_params("Max salples cannot be greater than object counts.");
    
    std::size_t m = max_samples == 0 ? X.rows() : max_samples;


    std::mt19937 gen(random_state);
    
    std::vector<std::uint32_t> seeds(n_estimators);
    for (std::size_t i = 0; i < n_estimators; ++i)
        seeds[i] = gen();
    
    std::vector<CartRegressor> forest;
    forest.reserve(n_estimators);
    for (std::size_t i = 0; i < n_estimators; ++i)
        forest.emplace_back(
            min_samples_split, 
            min_samples_leaf, 
            max_depth,
            fsp, 
            seeds[i]
        );
    
    _X = X;
    _y.reserve(y.size());
    for (const auto& t : y)
        _y.emplace_back(t);
    
    std::vector<std::vector<std::size_t>> forest_counts(n_estimators);
    if (bootstrap)
        for (std::size_t t = 0; t < n_estimators; ++t)
        {
            forest_counts[t].resize(_X.rows());
            for (std::size_t imp = 0; imp < m; ++imp)
            {
                std::size_t i = gen() % _X.rows();
                ++forest_counts[t][i];
            }
        }
    else
        for (auto& tree_counts : forest_counts)
            tree_counts.assign(_X.rows(), 1UL);
    run_tasks(n_estimators, n_jobs, [&](std::size_t t)
    {
        forest[t].fit_with_counts(_X, _y, forest_counts[t]);
    });

    _forest = std::move(forest);
}

void RandomForestClassifier::fit(
        const ds::Matrix& X,
        std::span<const double> y
    ) 
{
    _y.clear();
    _forest.clear();
    _classes.clear();

    if (X.rows() == 0)
        throw exc::invalid_train_sample("Train sample is empty.");
    if (X.cols() == 0)
        throw exc::invalid_train_sample("Train sample has no features");
    if (X.rows() != y.size()) 
        throw exc::invalid_target("Target column is greater/less than features.");
    if (fsp.mode == FeatureMode::Count
            && X.cols() < fsp.count)
        throw exc::invalid_model_params("Features count must be less than X.rows().");
    if (max_samples > X.rows())
        throw exc::invalid_model_params("Max salples cannot be greater than object counts.");
    
    std::size_t m = max_samples == 0 ? X.rows() : max_samples;

    std::mt19937 gen(random_state);
    
    std::vector<std::uint32_t> seeds(n_estimators);
    for (std::size_t i = 0; i < n_estimators; ++i)
        seeds[i] = gen();
    
    std::vector<CartClassifier> forest;
    forest.reserve(n_estimators);
    for (std::size_t i = 0; i < n_estimators; ++i)
        forest.emplace_back(
            min_samples_split, 
            min_samples_leaf, 
            max_depth,
            fsp, 
            seeds[i]
        );
    
    _X = X;
    _y.reserve(y.size());
    for (const auto& t : y)
        _y.emplace_back(t);
    for (double c : _y)
        if (std::find(_classes.begin(), _classes.end(), c) 
                ==  _classes.end())
            _classes.push_back(c);
    std::sort(_classes.begin(), _classes.end());
    
    std::vector<std::vector<std::size_t>> forest_counts(n_estimators);
    if (bootstrap)
        for (std::size_t t = 0; t < n_estimators; ++t)
        {
            forest_counts[t].resize(_X.rows());
            for (std::size_t imp = 0; imp < m; ++imp)
            {
                std::size_t i = gen() % _X.rows();
                ++forest_counts[t][i];
            }
        }
    else
        for (auto& tree_counts : forest_counts)
            tree_counts.assign(_X.rows(), 1UL);
    run_tasks(n_estimators, n_jobs, [&](std::size_t t)
    {
        forest[t].fit_with_counts(_X, _y, forest_counts[t]);
    });

    _forest = std::move(forest);
}

std::vector<double> RandomForestRegressor::predict(
        const ds::Matrix& X
    ) const 
{
    if (_forest.empty())
        throw exc::predict_before_fit("Predict method was called before fit.");
    if (X.cols() != _X.cols())
        throw exc::invalid_prediction_sample("Prediction sample is incompitable with train sample.");
    
    std::vector<std::vector<double>> answers(n_estimators);
    run_tasks(n_estimators, n_jobs, [&](std::size_t t)
    {
        answers[t] = _forest[t].predict(X);
    });

    std::vector<double> sums(X.rows(), 0.0);
    for (const auto& answer : answers)
        for (std::size_t i = 0; i < sums.size(); ++i)
            sums[i] += answer[i];
    for (double& s : sums)
        s /= n_estimators;
    return sums;
}

std::vector<double> RandomForestClassifier::predict(
        const ds::Matrix& X
    ) const 
{
    if (_forest.empty())
        throw exc::predict_before_fit("Predict method was called before fit.");
    if (X.cols() != _X.cols())
        throw exc::invalid_prediction_sample("Prediction sample is incompitable with train sample.");
    
    auto prob_sum_matrix = predict_proba(X);
    std::vector<double> probs(X.rows());
    for (std::size_t i = 0; i < prob_sum_matrix.rows(); ++i)
    {
        ds::MatrixSlice row = prob_sum_matrix(i, std::nullopt);
        std::size_t max_j = 0;
        for (std::size_t j = 1; j < prob_sum_matrix.cols(); ++j)
            if (row(j) > row(max_j))
                max_j = j;
                
        probs[i] = _classes[max_j];
    }
    return probs;
}

ds::Matrix RandomForestClassifier::predict_proba(
    const ds::Matrix& X
) const
{
    if (_forest.empty())
        throw exc::predict_before_fit("Predict method was called before fit.");
    if (X.cols() != _X.cols())
        throw exc::invalid_prediction_sample("Prediction sample is incompitable with train sample.");
    
    ds::Matrix prob_sum_matrix(
        X.rows(),
        _classes.size(),
        std::vector<std::string>(_classes.size(), ""),
        std::vector<double>(X.rows() * _classes.size(), 0.0)
    );
    std::vector<ds::Matrix> probabilities(n_estimators);
    run_tasks(n_estimators, n_jobs, [&](std::size_t t)
    {
        probabilities[t] = _forest[t].predict_proba(X);
    });

    for (const auto& probs : probabilities)
        for (std::size_t i = 0; i < probs.rows(); ++i)
            for (std::size_t j = 0; j < probs.cols(); ++j)
                prob_sum_matrix(i, j) += probs(i, j);
    for (std::size_t i = 0; i < prob_sum_matrix.rows(); ++i)
        for (std::size_t j = 0; j < prob_sum_matrix.cols(); ++j)
            prob_sum_matrix(i, j) /= n_estimators;
    return prob_sum_matrix;
}

std::span<const double> RandomForestClassifier::classes() const
{
    if (_classes.empty())
        throw exc::predict_before_fit("Classses() before fit.");
    return _classes;
}

}