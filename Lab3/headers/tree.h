#include <memory>
#include "model.h"

namespace model
{

struct Node;
using Leaf = std::variant<double,std::vector<double>>;
using Child = std::variant<Node, Leaf>;

struct Node
{
    Split split;
    std::unique_ptr<Child> left;
    std::unique_ptr<Child> right;
};

enum class FeatureMode { All, Sqrt, Count };
struct FeatureSearchParams
{
    FeatureMode mode = FeatureMode::All;
    std::size_t count = 1;
};

class CartTree 
{
protected:
    ds::Matrix train_X;
    std::vector<double> train_y;
    SplitFinder split_finder;
    SplitCriterion criterion; // defines in child classes
    FeatureSearchParams feature_search;

    std::size_t max_depth;
    std::size_t min_sample_split;
    std::size_t min_sample_leaf;
    std::uint32_t random_state;
    std::unique_ptr<Child> root;

    std::vector<std::size_t> feat_ids;
public:
    CartTree(
        std::size_t max_depth,
        std::size_t min_sample_split,
        std::size_t min_sample_leaf,
        FeatureSearchParams feature_search = {},
        std::uint32_t random_state = 0
    );

    std::unique_ptr<Child> try_split(
        std::span<std::size_t> obj_ids,
        std::size_t depth
    );

    virtual ~CartTree() = default;

    virtual void fit_with_counts(
        const ds::Matrix& X,
        std::span<const double> y,
        std::span<const std::size_t> counts
    );
protected:
    virtual Leaf grow_leaf(std::span<std::size_t> obj_ids)
    const noexcept = 0;

};

class CartRegressor : public CartTree, public IRegressor
{
public:
    CartRegressor(
        std::size_t max_depth,
        std::size_t min_sample_split,
        std::size_t min_sample_leaf,
        FeatureSearchParams feature_search = {},
        std::uint32_t random_state = 0
    );

    void fit(
        const ds::Matrix& features,
        std::span<const double> target
    ) override;

    void fit_with_counts(
        const ds::Matrix& X,
        std::span<const double> y,
        std::span<const std::size_t> counts
    ) override;

    std::vector<double> predict(
        const ds::Matrix& features
    ) const override;

protected:
    Leaf grow_leaf(std::span<std::size_t> obj_ids)
    const noexcept override; 
};

class CartClassifier : public CartTree, public IClassifier
{
    std::vector<double> _classes;
public:
    CartClassifier(
        std::size_t max_depth,
        std::size_t min_sample_split,
        std::size_t min_sample_leaf,
        FeatureSearchParams feature_search = {},
        std::uint32_t random_state = 0
    );

    void fit(
        const ds::Matrix& features,
        std::span<const double> target
    ) override;

    void fit_with_counts(
        const ds::Matrix& X,
        std::span<const double> y,
        std::span<const std::size_t> counts
    ) override;

    std::vector<double> predict(
        const ds::Matrix& features
    ) const override;

    ds::Matrix predict_proba(const ds::Matrix& X) 
    const override;

    std::span<const double> classes()
    const override;
protected:
    Leaf grow_leaf(std::span<std::size_t> obj_ids)
    const noexcept override; 
};


}