#include <stdexcept>

namespace exc
{

struct incompatible_vectors : std::invalid_argument
{
    using std::invalid_argument::invalid_argument;
};

struct invalid_k : std::invalid_argument
{
    using std::invalid_argument::invalid_argument;
};

struct invalid_min_samples_leaf : std::invalid_argument
{
    using std::invalid_argument::invalid_argument;
};

struct predict_before_fit : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

struct invalid_train_sample : std::invalid_argument
{
    using std::invalid_argument::invalid_argument;
};

struct invalid_prediction_sample : std::invalid_argument
{
    using std::invalid_argument::invalid_argument;
};

struct out_of_matrix : std::out_of_range
{
    using std::out_of_range::out_of_range;
};

struct invalid_target : std::invalid_argument
{
    using std::invalid_argument::invalid_argument;
};

struct invalid_axis_access : std::logic_error
{
    using std::logic_error::logic_error;
};

struct invalid_slice_usage : std::logic_error
{
    using std::logic_error::logic_error;
};

struct out_of_slice : std::out_of_range
{
    using std::out_of_range::out_of_range;
};

}

    
