#include "lab5.h"

#include <exception>
#include <iostream>

int main(int argc, char** argv)
{
    try
    {
        const auto args = lab5::parse_arguments(argc, argv);
        if (args.contains("help"))
        {
            lab5::print_help("evaluate_model");
            return 0;
        }
        return lab5::evaluate_model(args);
    }
    catch (const std::exception& error)
    {
        std::cerr << "evaluate_model: " << error.what() << '\n';
        return 1;
    }
}