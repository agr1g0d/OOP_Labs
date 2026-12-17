#include "lab5_internal.h"

namespace lab5::detail
{
std::string trim(std::string value)
{
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos)
        return {};
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::string unquote(std::string value)
{
    value = trim(std::move(value));
    if (value.size() >= 2 &&
        ((value.front() == '"' && value.back() == '"') ||
         (value.front() == '\'' && value.back() == '\'')))
        return value.substr(1, value.size() - 2);
    return value;
}

std::vector<std::string> parse_csv_row(const std::string& line)
{
    std::vector<std::string> result;
    std::string cell;
    bool quoted = false;
    for (std::size_t i = 0; i < line.size(); ++i)
    {
        const char ch = line[i];
        if (ch == '"')
        {
            if (quoted && i + 1 < line.size() && line[i + 1] == '"')
            {
                cell.push_back('"');
                ++i;
            }
            else
                quoted = !quoted;
        }
        else if (ch == ',' && !quoted)
        {
            result.push_back(std::move(cell));
            cell.clear();
        }
        else
            cell.push_back(ch);
    }
    if (quoted)
        throw std::runtime_error("CSV contains an unterminated quoted field.");
    result.push_back(std::move(cell));
    return result;
}

std::string csv_escape(const std::string& value)
{
    if (value.find_first_of(",\"\r\n") == std::string::npos)
        return value;
    std::string result = "\"";
    for (char ch : value)
    {
        if (ch == '"')
            result.push_back('"');
        result.push_back(ch);
    }
    result.push_back('"');
    return result;
}

bool parse_number(const std::string& value, double& number)
{
    if (value.empty() || value == missing_value)
        return false;
    std::istringstream input(value);
    input >> number;
    return input && input.peek() == std::char_traits<char>::eof() &&
           std::isfinite(number);
}

std::string lower(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) {
                       return static_cast<char>(std::tolower(ch));
                   });
    return value;
}

std::string required(const std::map<std::string, std::string>& values,
                     const std::string& key)
{
    const auto found = values.find(key);
    if (found == values.end() || found->second.empty())
        throw std::invalid_argument("Missing required option --" + key + ".");
    return found->second;
}

std::string value_or(const std::map<std::string, std::string>& values,
                     const std::string& key, const std::string& fallback)
{
    const auto found = values.find(key);
    return found == values.end() ? fallback : found->second;
}

double parse_real(const std::string& text, const std::string& name)
{
    std::size_t consumed = 0;
    double result = 0;
    try
    {
        result = std::stod(text, &consumed);
    }
    catch (const std::exception&)
    {
        throw std::invalid_argument("Invalid number for " + name + ": " + text);
    }
    if (consumed != text.size() || !std::isfinite(result))
        throw std::invalid_argument("Invalid number for " + name + ": " + text);
    return result;
}

std::vector<std::string> parse_values(const std::string& text)
{
    const std::string clean = trim(text);
    if (clean.size() < 2 || clean.front() != '[' || clean.back() != ']')
        throw std::invalid_argument("Expected a YAML list in: " + text);
    std::vector<std::string> result;
    std::string current;
    bool quoted = false;
    char quote = '\0';
    for (std::size_t i = 1; i + 1 < clean.size(); ++i)
    {
        const char ch = clean[i];
        if ((ch == '"' || ch == '\'') && (!quoted || ch == quote))
        {
            quoted = !quoted;
            quote = quoted ? ch : '\0';
        }
        else if (ch == ',' && !quoted)
        {
            if (!trim(current).empty())
                result.push_back(unquote(current));
            current.clear();
        }
        else
            current.push_back(ch);
    }
    if (!trim(current).empty())
        result.push_back(unquote(current));
    if (result.empty())
        throw std::invalid_argument("Search value list must not be empty.");
    return result;
}

Task parse_task(const std::string& value)
{
    if (value == "regression")
        return Task::Regression;
    if (value == "classification")
        return Task::Classification;
    throw std::invalid_argument("task must be regression or classification.");
}

Metric parse_metric(const std::string& value)
{
    if (value == "mse") return Metric::Mse;
    if (value == "mae") return Metric::Mae;
    if (value == "r2") return Metric::R2;
    if (value == "accuracy") return Metric::Accuracy;
    if (value == "precision") return Metric::Precision;
    if (value == "recall") return Metric::Recall;
    if (value == "f1") return Metric::F1;
    throw std::invalid_argument("Unknown scoring metric: " + value);
}

std::string json_escape(const std::string& value)
{
    std::string result;
    for (char ch : value)
    {
        if (ch == '"' || ch == '\\')
            result.push_back('\\');
        if (ch == '\n')
            result += "\\n";
        else if (ch != '\r')
            result.push_back(ch);
    }
    return result;
}

void ensure_parent(const std::string& path)
{
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty())
        std::filesystem::create_directories(parent);
}

} // namespace lab5::detail

