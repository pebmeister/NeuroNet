#pragma once

#include <vector>
#include <cstddef>
#include <stdexcept>

class InputLayer
{
private:
    std::vector<double> inputs;

public:
    explicit InputLayer(std::size_t input_count)
        : inputs(input_count, 0.0)
    {
        if (input_count == 0)
        {
            throw std::invalid_argument(
                "InputLayer must have at least one input");
        }
    }

    // Set one input value
    void SetInput(std::size_t index, double value)
    {
        if (index >= inputs.size())
        {
            throw std::out_of_range(
                "Input index out of range");
        }

        inputs[index] = value;
    }

    // Retrieve one input value
    double GetInput(std::size_t index) const
    {
        if (index >= inputs.size())
        {
            throw std::out_of_range(
                "Input index out of range");
        }

        return inputs[index];
    }

    // Accept a complete vector of input values
    const std::vector<double>& Forward(
        const std::vector<double>& values)
    {
        if (values.size() != inputs.size())
        {
            throw std::invalid_argument(
                "Incorrect number of inputs");
        }

        inputs = values;
        return inputs;
    }

    // Return all values produced by this layer
    const std::vector<double>& GetOutputs() const noexcept
    {
        return inputs;
    }

    std::size_t Size() const noexcept
    {
        return inputs.size();
    }
};
