#include "lab5_internal.h"

namespace lab5
{
using namespace detail;

Preprocessor::Preprocessor(PreprocessingConfig config)
    : config_(std::move(config))
{
}

void Preprocessor::fit(const Table& train)
{
    features_.clear();
    output_names_.clear();
    for (std::size_t column = 0; column < train.columns.size(); ++column)
    {
        if (column == train.target)
            continue;
        Feature feature;
        feature.column = column;
        feature.numeric = train.numeric[column];
        if (feature.numeric)
        {
            std::vector<double> observed;
            for (const auto& value : train.values[column])
            {
                if (!value)
                    continue;
                double number = 0;
                if (!parse_number(*value, number))
                    throw std::invalid_argument("Numeric feature contains a non-numeric value.");
                observed.push_back(number);
            }
            if (observed.empty())
                throw std::invalid_argument("Cannot fit numeric feature with no observed values: " +
                                            train.columns[column]);
            std::sort(observed.begin(), observed.end());
            const double mean = std::accumulate(observed.begin(), observed.end(), 0.0)
                                / static_cast<double>(observed.size());
            const auto quantile = [&](double proportion) {
                const double position = proportion * (observed.size() - 1);
                const auto lower_index = static_cast<std::size_t>(position);
                const auto upper_index = std::min(lower_index + 1, observed.size() - 1);
                const double fraction = position - lower_index;
                return observed[lower_index] * (1 - fraction) +
                       observed[upper_index] * fraction;
            };
            if (config_.numeric_imputation == "mean")
                feature.fill = mean;
            else if (config_.numeric_imputation == "zero")
                feature.fill = 0;
            else
                feature.fill = quantile(0.5);
            if (config_.numeric_scaling == "min-max")
            {
                feature.center = observed.front();
                feature.scale = observed.back() - observed.front();
            }
            else if (config_.numeric_scaling == "standard")
            {
                feature.center = mean;
                double variance = 0;
                for (double value : observed)
                    variance += (value - mean) * (value - mean);
                feature.scale = std::sqrt(variance / observed.size());
            }
            else if (config_.numeric_scaling == "robust")
            {
                feature.center = quantile(0.5);
                feature.scale = quantile(0.75) - quantile(0.25);
            }
            if (std::abs(feature.scale) <= epsilon)
                feature.scale = 1;
            output_names_.push_back(train.columns[column]);
        }
        else
        {
            std::map<std::string, std::size_t> frequencies;
            for (const auto& value : train.values[column])
            {
                const std::string category = value ? *value :
                    (config_.categorical_imputation == "missing" ? "__MISSING__" : "");
                if (!category.empty())
                    ++frequencies[category];
            }
            if (frequencies.empty())
                throw std::invalid_argument("Cannot fit categorical feature with no observed values: " +
                                            train.columns[column]);
            std::string most_frequent;
            std::size_t maximum = 0;
            for (const auto& [category, frequency] : frequencies)
                if (frequency > maximum)
                {
                    maximum = frequency;
                    most_frequent = category;
                }
            feature.categorical_fill = config_.categorical_imputation == "missing"
                ? "__MISSING__" : most_frequent;
            for (const auto& value : train.values[column])
                feature.categories.push_back(value ? *value : feature.categorical_fill);
            std::set<std::string> categories(feature.categories.begin(),
                                             feature.categories.end());
            feature.categories.assign(categories.begin(), categories.end());
            if (config_.categorical_encoding == "one_hot")
                for (const auto& category : feature.categories)
                    output_names_.push_back(train.columns[column] + "_" + category);
            else
                output_names_.push_back(train.columns[column]);
        }
        features_.push_back(std::move(feature));
    }
    if (features_.empty())
        throw std::invalid_argument("Dataset has no input features.");
    fitted_ = true;
}

ds::Matrix Preprocessor::transform(const Table& input) const
{
    if (!fitted_)
        throw std::logic_error("Preprocessor must be fitted before transform.");
    std::vector<ds::EncodedColumn> encoded(output_names_.size());
    for (std::size_t i = 0; i < output_names_.size(); ++i)
        encoded[i].name = output_names_[i];
    for (std::size_t row = 0; row < input.source_indices.size(); ++row)
    {
        std::size_t output_column = 0;
        for (const auto& feature : features_)
        {
            const auto& value = input.values[feature.column][row];
            if (feature.numeric)
            {
                double number = feature.fill;
                if (value && !parse_number(*value, number))
                    throw std::invalid_argument("Numeric feature contains a non-numeric value.");
                encoded[output_column++].values.push_back(
                    (number - feature.center) / feature.scale);
            }
            else
            {
                const std::string category = value ? *value :
                    feature.categorical_fill;
                if (config_.categorical_encoding == "ordinal")
                {
                    const auto found = std::lower_bound(feature.categories.begin(),
                                                        feature.categories.end(),
                                                        category);
                    encoded[output_column++].values.push_back(
                        found == feature.categories.end() || *found != category ? -1.0
                        : static_cast<double>(found - feature.categories.begin()));
                }
                else
                {
                    for (const auto& known : feature.categories)
                        encoded[output_column++].values.push_back(
                            category == known ? 1.0 : 0.0);
                }
            }
        }
    }
    return ds::Matrix(std::move(encoded), input.source_indices.size());
}

std::vector<std::string> Preprocessor::feature_names() const
{
    if (!fitted_)
        throw std::logic_error("Preprocessor must be fitted before feature_names.");
    return output_names_;
}

} // namespace lab5
