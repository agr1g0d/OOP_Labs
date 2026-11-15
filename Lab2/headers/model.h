#include "dataset.h"
#include <memory>

namespace model
{

inline std::size_t MIN_SAMPLES_LEAF;

class IModel
{
public:
    virtual ~IModel() = default;

    virtual void fit(
        const ds::Matrix& features,
        std::span<const double> target
    ) = 0;

    virtual std::vector<double> predict(
        const ds::Matrix& features
    ) const = 0;
};

class IRegressor : public IModel {};

class IClassifier : public IModel
{
public:
    virtual ds::Matrix predict_proba(const ds::Matrix& X) const = 0;
    virtual std::span<const double> classes() const = 0;
};

enum class SplitCriterion { Variance, Gini };

struct Agregates
{
    std::size_t m;
    std::size_t m_L;
    std::span<const double> target;
    std::span<const std::size_t> ids;
    std::span<const std::size_t> counts;

    Agregates(
        std::span<const double> target,
        std::span<const std::size_t> ids,
        std::span<const std::size_t> counts
    );
    virtual ~Agregates() = default;
    virtual void reset() = 0;
    virtual double score() const = 0;
    virtual void move(std::size_t i) = 0;
};

struct AgregatesVariance : public Agregates
{
    double S;
    double S_L;
    AgregatesVariance(
        std::span<const double> target,
        std::span<const std::size_t> ids,
        std::span<const std::size_t> counts   
    );
    virtual void reset() override;
    virtual double score() const override;
    virtual void move(std::size_t i) override;
};

struct AgregatesGini : public Agregates
{
    double A;
    double A_L;
    std::unordered_map<double, std::size_t> nc;
    std::unordered_map<double, std::size_t> nc_L;
    AgregatesGini(
        std::span<const double> target,
        std::span<const std::size_t> ids,
        std::span<const std::size_t> counts 
    );
    virtual void reset() override;
    virtual double score() const override;
    virtual void move(std::size_t i) override;
};

struct Split {
    std::size_t feature;
    double threshold;
    double score;
};

struct FeatureSplitResult
{
    bool is_constant;
    std::optional<Split> best;
};

class SplitFinder {
public:
    std::optional<Split> find_best(
        const ds::Matrix& X,
        std::span<const double> y,
        std::span<const std::size_t> obj_ids,
        std::span<const std::size_t> feat_ids,
        SplitCriterion criterion,
        std::size_t min_samples_leaf,
        std::span<const std::size_t> counts = {}
    ) const;
    
    std::optional<Split> find_until_variable(
        const ds::Matrix& X,
        std::span<const double> y,
        std::span<std::size_t> obj_ids,
        std::span<std::size_t> feat_ids,
        std::span<std::size_t> feat_mask,
        SplitCriterion criterion,
        std::size_t min_samples_leaf,
        std::span<const std::size_t> counts,
        bool strict_stop
    ) const;

    FeatureSplitResult find_for_feature(
        const ds::Matrix& X,
        std::span<std::size_t> order,
        std::size_t feature,
        std::size_t min_samples_leaf,
        std::shared_ptr<Agregates> agr
    ) const;

};

class DecisionStump : public IModel
{
protected:
    ds::Matrix train_X;
    std::vector<double> train_y;

    SplitCriterion criterion;
    std::size_t min_samples_leaf;

    Split split;
    double left_prediction;
    double right_prediction;
public:
    DecisionStump(SplitCriterion criterion, 
        std::size_t min_samples_leaf);

    void fit(
        const ds::Matrix& features,
        std::span<const double> target
    ) override;

    std::vector<double> predict(
        const ds::Matrix& features
    ) const override;

    inline std::size_t split_feature() const
    { return split.feature; }

    inline double split_threshold() const
    { return split.threshold; }
};



}