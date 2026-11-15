#pragma once

#include "tree.h"

namespace model
{

inline std::size_t FOREST_N_ESTIMATORS = 100;
inline bool FOREST_BOOTSTRAP = true;
inline std::size_t FOREST_MAX_SAMPLES = 0;
inline std::size_t FOREST_MAX_DEPTH = SIZE_MAX;
inline std::size_t FOREST_MIN_SAMPLES_SPLIT = 2;
inline std::uint32_t FOREST_RANDOM_STATE = 42;
inline std::size_t FOREST_N_JOBS = 1;
inline FeatureSearchParams FOREST_REGRESSOR_FEATURE_SEARCH{
    FeatureMode::All, 0};
inline FeatureSearchParams FOREST_CLASSIFIER_FEATURE_SEARCH{
    FeatureMode::Sqrt, 0};


class RandomForest
{
protected:
    std::size_t n_estimators;
    std::size_t max_samples;
    std::size_t max_depth;
    std::size_t min_samples_split;
    std::size_t min_samples_leaf;
    std::size_t n_jobs;
    std::uint32_t random_state;
    bool bootstrap;
    FeatureSearchParams fsp;

    ds::Matrix _X;
    std::vector<double> _y;
public:
    
    RandomForest(
        std::size_t min_samples_split,
        std::size_t min_samples_leaf,
        std::uint32_t random_state,
        std::size_t n_jobs,
        FeatureSearchParams fsp,
        std::size_t max_depth = SIZE_MAX,
        std::size_t n_estimators = 100,
        bool bootstrap = true,
        std::size_t max_samples = 0
    );
};

class RandomForestRegressor : public IRegressor, public RandomForest
{
    std::vector<CartRegressor> _forest;
public:

    RandomForestRegressor(
        std::size_t min_samples_split,
        std::size_t min_samples_leaf,
        std::uint32_t random_state,
        std::size_t n_jobs,
        FeatureSearchParams fsp = {FeatureMode::All, 0},
        std::size_t max_depth = SIZE_MAX,
        std::size_t n_estimators = 100,
        bool bootstrap = true,
        std::size_t max_samples = 0
    );

    void fit(
        const ds::Matrix& X,
        std::span<const double> y
    ) override;

    std::vector<double> predict(
        const ds::Matrix& X
    ) const override;

};

class RandomForestClassifier : public IClassifier, public RandomForest
{
    std::vector<CartClassifier> _forest;
    std::vector<double> _classes;
public:
    RandomForestClassifier(
        std::size_t min_samples_split,
        std::size_t min_samples_leaf,
        std::uint32_t random_state,
        std::size_t n_jobs,
        FeatureSearchParams fsp = {FeatureMode::Sqrt, 0},
        std::size_t max_depth = SIZE_MAX,
        std::size_t n_estimators = 100,
        bool bootstrap = true,
        std::size_t max_samples = 0
    );

    void fit(
        const ds::Matrix& X,
        std::span<const double> y
    ) override;

    std::vector<double> predict(
        const ds::Matrix& X
    ) const override;

    ds::Matrix predict_proba(const ds::Matrix& X) 
    const override;

    std::span<const double> classes()
    const override;
};

}