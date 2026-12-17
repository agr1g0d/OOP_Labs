#include "lab5_internal.h"

namespace lab5
{
using namespace detail;

void print_help(const std::string& app)
{
    if (app == "prepare_data")
    {
        std::cout << "Usage: prepare_data --input FILE --target NAME "
                     "--train-output FILE --test-output FILE --stats-output FILE "
                     "[--task regression|classification] [--test-size 0.2] "
                     "[--random-state 42] [--feature NAME]\n";
    }
    else if (app == "tune_model")
    {
        std::cout << "Usage: tune_model --train FILE --target NAME "
                     "--preprocessing-config FILE --config FILE "
                     "--results-output FILE --best-config-output FILE\n";
    }
    else
    {
        std::cout << "Usage: evaluate_model --train FILE --test FILE --target NAME "
                     "--preprocessing-config FILE --model-config FILE "
                     "--metrics-output FILE --predictions-output FILE "
                     "[--feature-importance] "
                     "[--importance-repeats 5] "
                     "[--importance-random-state 123 --importance-output FILE]\n";
    }
}

} // namespace lab5
