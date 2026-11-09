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


class CartTree 
{
protected:
    ds::Matrix train_X;
    std::vector<double> train_y;
    SplitFinder split_finder;
    SplitCriterion criterion; // defines in child classes

    std::size_t max_depth;
    std::size_t min_sample_split;
    std::size_t min_sample_leaf;
    std::unique_ptr<Child> root;

    std::vector<std::size_t> feat_ids;
public:
    CartTree(
        std::size_t max_depth,
        std::size_t min_sample_split,
        std::size_t min_sample_leaf
    );

    std::unique_ptr<Child> try_split(
        std::span<std::size_t> obj_ids,
        std::size_t depth
    );

    virtual ~CartTree() = default;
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
        std::size_t min_sample_leaf
    );

    virtual void fit(
        const ds::Matrix& features,
        std::span<const double> target
    ) override;

    virtual std::vector<double> predict(
        const ds::Matrix& features
    ) const override;
protected:
    virtual Leaf grow_leaf(std::span<std::size_t> obj_ids)
    const noexcept override; 
};

class CartClassifier : public CartTree, public IClassifier
{
    std::vector<double> _classes;
public:
    CartClassifier(
        std::size_t max_depth,
        std::size_t min_sample_split,
        std::size_t min_sample_leaf
    );

    virtual void fit(
        const ds::Matrix& features,
        std::span<const double> target
    ) override;

    virtual std::vector<double> predict(
        const ds::Matrix& features
    ) const override;

    virtual ds::Matrix predict_proba(const ds::Matrix& X) 
        const override;

    virtual std::span<const double> classes()
        const override;
protected:
    virtual Leaf grow_leaf(std::span<std::size_t> obj_ids)
    const noexcept override; 
};


}