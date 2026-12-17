#include "lab5_internal.h"

namespace lab5::detail
{
void write_column_stats(std::ostream& output, const Table& data,
                        std::size_t column)
{
    std::size_t missing = 0;
    std::set<std::string> categories;
    std::vector<double> numbers;
    for (const auto& value : data.values[column])
    {
        if (!value)
        {
            ++missing;
            continue;
        }
        double number = 0;
        if (data.numeric[column] && parse_number(*value, number))
            numbers.push_back(number);
        else
            categories.insert(*value);
    }
    output << "{\"missing\": " << missing;
    if (data.numeric[column] && !numbers.empty())
    {
        const double mean = std::accumulate(numbers.begin(), numbers.end(), 0.0)
                            / static_cast<double>(numbers.size());
        const auto [minimum, maximum] =
            std::minmax_element(numbers.begin(), numbers.end());
        output << ", \"min\": " << *minimum << ", \"max\": " << *maximum
               << ", \"mean\": " << mean;
    }
    else
        output << ", \"distinct\": " << categories.size();
    output << '}';
}

void write_stats(const Table& original, const Table& train, const Table& test,
                 double test_size,
                 std::uint32_t seed, const std::string& path)
{
    ensure_parent(path);
    std::ofstream output(path);
    if (!output)
        throw std::runtime_error("Cannot write statistics file: " + path);
    output << "{\n  \"rows\": " << original.source_indices.size()
           << ",\n  \"features\": " << original.columns.size() - 1
           << ",\n  \"target\": \"" << json_escape(original.columns[original.target])
           << "\",\n  \"train_rows\": " << train.source_indices.size()
           << ",\n  \"test_rows\": " << test.source_indices.size()
           << ",\n  \"test_size\": " << test_size
           << ",\n  \"random_state\": " << seed << ",\n  \"columns\": [\n";
    for (std::size_t column = 0; column < original.columns.size(); ++column)
    {
        output << "    {\"name\": \"" << json_escape(original.columns[column])
               << "\", \"type\": \""
               << (original.numeric[column] ? "numeric" : "categorical")
               << "\", \"source\": ";
        write_column_stats(output, original, column);
        output << ", \"train\": ";
        write_column_stats(output, train, column);
        output << ", \"test\": ";
        write_column_stats(output, test, column);
        output << "}" << (column + 1 == original.columns.size() ? "\n" : ",\n");
    }
    output << "  ]\n}\n";
    if (!output)
        throw std::runtime_error("Failed writing statistics file: " + path);
}

} // namespace lab5::detail

namespace lab5
{
using namespace detail;

Table read_csv(const std::string& path, const std::string& target)
{
    std::ifstream input(path);
    if (!input)
        throw std::runtime_error("Cannot open CSV file: " + path);
    std::string line;
    if (!std::getline(input, line))
        throw std::runtime_error("CSV file is empty: " + path);
    auto headers = parse_csv_row(line);
    for (auto& header : headers)
        header = trim(std::move(header));
    if (headers.empty())
        throw std::runtime_error("CSV file has no columns: " + path);
    Table table;
    std::size_t stored_index_column = headers.size();
    const auto index_it = std::find(headers.begin(), headers.end(), row_index_column);
    if (index_it != headers.end())
    {
        stored_index_column = static_cast<std::size_t>(index_it - headers.begin());
        headers.erase(index_it);
    }
    if (std::find(headers.begin(), headers.end(), row_index_column) != headers.end())
        throw std::invalid_argument("Input uses the reserved column name __lab5_index.");
    const auto target_it = std::find(headers.begin(), headers.end(), target);
    if (target_it == headers.end())
        throw std::invalid_argument("Target column not found: " + target);
    table.target = static_cast<std::size_t>(target_it - headers.begin());
    table.columns = std::move(headers);
    table.values.resize(table.columns.size());
    while (std::getline(input, line))
    {
        if (trim(line).empty())
            continue;
        auto cells = parse_csv_row(line);
        if (stored_index_column != table.columns.size())
        {
            if (cells.size() != table.columns.size() + 1)
                throw std::runtime_error("CSV row has a different number of columns.");
            table.source_indices.push_back(parse_integer<std::size_t>(
                cells[stored_index_column], "saved row index"));
            cells.erase(cells.begin() + static_cast<std::ptrdiff_t>(stored_index_column));
        }
        else
            table.source_indices.push_back(table.source_indices.size());
        if (cells.size() != table.columns.size())
            throw std::runtime_error("CSV row has a different number of columns.");
        for (std::size_t column = 0; column < cells.size(); ++column)
        {
            const std::string cell = trim(std::move(cells[column]));
            if (cell.empty() || cell == missing_value)
                table.values[column].push_back(std::nullopt);
            else
                table.values[column].push_back(cell);
        }
    }
    if (table.source_indices.empty())
        throw std::runtime_error("CSV file has no data rows: " + path);
    table.numeric.resize(table.columns.size(), true);
    for (std::size_t column = 0; column < table.columns.size(); ++column)
    {
        for (const auto& value : table.values[column])
        {
            if (!value)
                continue;
            double number = 0;
            if (!parse_number(*value, number))
            {
                table.numeric[column] = false;
                break;
            }
        }
    }
    return table;
}

void write_csv(const Table& table, const std::string& path)
{
    ensure_parent(path);
    std::ofstream output(path);
    if (!output)
        throw std::runtime_error("Cannot write CSV file: " + path);
    output << row_index_column;
    for (const auto& name : table.columns)
        output << ',' << csv_escape(name);
    output << '\n';
    for (std::size_t row = 0; row < table.source_indices.size(); ++row)
    {
        output << table.source_indices[row];
        for (const auto& column : table.values)
        {
            output << ',';
            if (column[row])
                output << csv_escape(*column[row]);
            else
                output << missing_value;
        }
        output << '\n';
    }
    if (!output)
        throw std::runtime_error("Failed writing CSV file: " + path);
}

Table select_rows(const Table& table, const std::vector<std::size_t>& rows)
{
    Table result;
    result.columns = table.columns;
    result.numeric = table.numeric;
    result.target = table.target;
    result.values.resize(table.columns.size());
    result.source_indices.reserve(rows.size());
    for (std::size_t row : rows)
    {
        if (row >= table.source_indices.size())
            throw std::out_of_range("Selected row is outside the data table.");
        result.source_indices.push_back(table.source_indices[row]);
        for (std::size_t column = 0; column < table.columns.size(); ++column)
            result.values[column].push_back(table.values[column][row]);
    }
    return result;
}

int prepare_data(const std::map<std::string, std::string>& args)
{
    const std::string input_path = required(args, "input");
    const std::string target = required(args, "target");
    const std::string train_path = required(args, "train-output");
    const std::string test_path = required(args, "test-output");
    const std::string stats_path = required(args, "stats-output");
    const double test_size = parse_real(value_or(args, "test-size", "0.2"), "test-size");
    const auto seed = parse_integer<std::uint32_t>(
        value_or(args, "random-state", "42"), "random-state");
    if (test_size <= 0 || test_size >= 1)
        throw std::invalid_argument("test-size must be between 0 and 1.");
    Table data = read_csv(input_path, target);
    std::cout << "Dataset summary\nRows: " << data.source_indices.size()
              << ", columns: " << data.columns.size()
              << ", target: " << target << '\n'
              << std::left << std::setw(24) << "Feature"
              << std::setw(14) << "Type" << "Missing\n";
    for (std::size_t column = 0; column < data.columns.size(); ++column)
    {
        const auto missing = std::count_if(
            data.values[column].begin(), data.values[column].end(),
            [](const auto& value) { return !value; });
        std::cout << std::left << std::setw(24) << data.columns[column]
                  << std::setw(14)
                  << (data.numeric[column] ? "numeric" : "categorical")
                  << missing << " ("
                  << std::fixed << std::setprecision(2)
                  << 100.0 * missing / data.source_indices.size() << "%)\n";
    }
    if (args.contains("feature"))
    {
        const auto found = std::find(data.columns.begin(), data.columns.end(),
                                     args.at("feature"));
        if (found == data.columns.end() ||
            static_cast<std::size_t>(found - data.columns.begin()) == data.target)
            throw std::invalid_argument("Requested feature is not an input feature.");
        const auto column = static_cast<std::size_t>(found - data.columns.begin());
        std::size_t missing = 0;
        if (data.numeric[column])
        {
            std::vector<double> values;
            for (const auto& value : data.values[column])
            {
                if (!value)
                    ++missing;
                else
                {
                    double number = 0;
                    if (!parse_number(*value, number))
                        throw std::invalid_argument("Numeric feature contains invalid values.");
                    values.push_back(number);
                }
            }
            if (values.empty())
                throw std::invalid_argument("Selected numeric feature has no observations.");
            std::sort(values.begin(), values.end());
            const double mean = std::accumulate(values.begin(), values.end(), 0.0)
                                / static_cast<double>(values.size());
            double variance = 0;
            for (double value : values)
                variance += (value - mean) * (value - mean);
            variance /= static_cast<double>(values.size());
            std::cout << "Feature: " << *found << " (numeric)\n"
                      << "Rows: " << data.source_indices.size()
                      << ", missing: " << missing
                      << ", unique: "
                      << std::set<double>(values.begin(), values.end()).size()
                      << "\nMin: " << values.front()
                      << ", median: " << values[values.size() / 2]
                      << ", mean: " << mean
                      << ", max: " << values.back()
                      << ", variance: " << variance << '\n';
        }
        else
        {
            std::map<std::string, std::size_t> counts;
            for (const auto& value : data.values[column])
                if (value)
                    ++counts[*value];
                else
                    ++missing;
            std::cout << "Feature: " << *found << " (categorical)\n"
                      << "Rows: " << data.source_indices.size()
                      << ", missing: " << missing
                      << ", categories: " << counts.size() << '\n';
            for (const auto& [category, count] : counts)
                std::cout << "  " << category << ": " << count << '\n';
        }
    }
    const std::string task_name = value_or(args, "task", "");
    const Task task = task_name.empty()
        ? (data.numeric[data.target] ? Task::Regression : Task::Classification)
        : parse_task(task_name);
    if (task == Task::Classification && data.numeric[data.target])
    {
        std::set<std::string> labels;
        for (const auto& value : data.values[data.target])
            if (value) labels.insert(*value);
        if (labels.size() > 20)
            throw std::invalid_argument(
                "Numeric target has many distinct values; specify --task regression.");
    }
    std::vector<std::size_t> train_rows;
    std::vector<std::size_t> test_rows;
    std::mt19937 generator(seed);
    if (task == Task::Classification)
    {
        std::map<std::string, std::vector<std::size_t>> by_class;
        for (std::size_t i = 0; i < data.source_indices.size(); ++i)
        {
            const auto& label = data.values[data.target][i];
            if (!label)
                throw std::invalid_argument("Target column contains missing values.");
            by_class[*label].push_back(i);
        }
        for (auto& [label, rows] : by_class)
        {
            static_cast<void>(label);
            if (rows.size() < 2)
                throw std::invalid_argument(
                    "Stratified split needs at least two rows per class.");
            std::shuffle(rows.begin(), rows.end(), generator);
            const auto count = std::clamp<std::size_t>(
                static_cast<std::size_t>(std::llround(rows.size() * test_size)),
                1, rows.size() - 1);
            test_rows.insert(test_rows.end(), rows.begin(), rows.begin() + count);
            train_rows.insert(train_rows.end(), rows.begin() + count, rows.end());
        }
    }
    else
    {
        for (const auto& value : data.values[data.target])
        {
            double number = 0;
            if (!value || !parse_number(*value, number))
                throw std::invalid_argument("Regression target must contain finite numbers.");
        }
        std::vector<std::size_t> rows = all_row_indices(data);
        std::shuffle(rows.begin(), rows.end(), generator);
        const auto count = static_cast<std::size_t>(
            std::llround(rows.size() * test_size));
        if (count == 0 || count == rows.size())
            throw std::invalid_argument("test-size produces an empty train or test split.");
        test_rows.assign(rows.begin(), rows.begin() + count);
        train_rows.assign(rows.begin() + count, rows.end());
    }
    std::shuffle(train_rows.begin(), train_rows.end(), generator);
    std::shuffle(test_rows.begin(), test_rows.end(), generator);
    Table train = select_rows(data, train_rows);
    Table test = select_rows(data, test_rows);
    write_csv(train, train_path);
    write_csv(test, test_path);
    write_stats(data, train, test, test_size, seed, stats_path);
    std::cout << "Rows: " << data.source_indices.size()
              << ", features: " << data.columns.size() - 1
              << ", target: " << target << '\n'
              << "Train: " << train_rows.size() << ", test: " << test_rows.size()
              << " (stratified: " << (task == Task::Classification ? "yes" : "no")
              << ")\nSaved raw rows and statistics.\n";
    return 0;
}

} // namespace lab5
