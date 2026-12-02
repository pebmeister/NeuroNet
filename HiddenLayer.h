#pragma once

#include <vector>
#include <cstddef>
#include <stdexcept>
#include <random>
#include <cmath>

class HiddenLayer
{
private:
	std::size_t input_count;
	std::size_t neuron_count;

	std::vector<std::vector<double>> weights;
	std::vector<double> biases;
	std::vector<double> outputs;

	// Inputs from the most recent forward pass
	std::vector<double> last_inputs;

	// Gradients for weights and biases
	std::vector<std::vector<double>> weight_gradients;
	std::vector<double> bias_gradients;

	bool has_forward_pass = false;
	bool gradients_ready = false;

	static double Sigmoid(double value)
	{
		if (value >= 0.0)
		{
			return 1.0 / (1.0 + std::exp(-value));
		}

		const double exp_value = std::exp(value);
		return exp_value / (1.0 + exp_value);
	}

public:
	explicit HiddenLayer(
	    std::size_t inputs,
	    std::size_t neurons,
	    unsigned int seed = std::random_device{}())
		: input_count(inputs),
		  neuron_count(neurons),
		  weights(neurons, std::vector<double>(inputs)),
		  biases(neurons, 0.0),
		  outputs(neurons, 0.0),
		  last_inputs(inputs, 0.0),
		  weight_gradients(
		      neurons, std::vector<double>(inputs, 0.0)),
		  bias_gradients(neurons, 0.0)
	{
		if (inputs == 0 || neurons == 0)
		{
			throw std::invalid_argument(
			    "HiddenLayer dimensions must be greater than zero");
		}

		std::mt19937 generator(seed);

		const double limit = std::sqrt(
		                         6.0 / (static_cast<double>(inputs) +
		                                static_cast<double>(neurons)));

		std::uniform_real_distribution<double> distribution(
		    -limit, limit);

		for (auto& neuron_weights : weights)
		{
			for (double& weight : neuron_weights)
			{
				weight = distribution(generator);
			}
		}
	}

	const std::vector<double>& Forward(
	    const std::vector<double>& inputs)
	{
		if (inputs.size() != input_count)
		{
			throw std::invalid_argument(
			    "Incorrect number of inputs");
		}

		last_inputs = inputs;
		has_forward_pass = true;
		gradients_ready = false;

		for (std::size_t neuron = 0;
		        neuron < neuron_count; ++neuron)
		{
			double sum = biases[neuron];

			for (std::size_t i = 0; i < input_count; ++i)
			{
				sum += inputs[i] * weights[neuron][i];
			}

			outputs[neuron] = Sigmoid(sum);
		}

		return outputs;
	}

	void CalculateGradients(
	    const std::vector<double>& deltas)
	{
		if (!has_forward_pass)
		{
			throw std::logic_error(
			    "Forward must be called before CalculateGradients");
		}

		if (deltas.size() != neuron_count)
		{
			throw std::invalid_argument(
			    "Incorrect number of neuron deltas");
		}

		for (std::size_t neuron = 0;
		        neuron < neuron_count; ++neuron)
		{
			bias_gradients[neuron] = deltas[neuron];

			for (std::size_t i = 0;
			        i < input_count; ++i)
			{
				weight_gradients[neuron][i] =
				    deltas[neuron] * last_inputs[i];
			}
		}

		gradients_ready = true;
	}

	void UpdateWeights(double learning_rate)
	{
		if (!gradients_ready)
		{
			throw std::logic_error(
			    "CalculateGradients must be called before UpdateWeights");
		}

		if (!std::isfinite(learning_rate) ||
		        learning_rate <= 0.0)
		{
			throw std::invalid_argument(
			    "Learning rate must be positive and finite");
		}

		for (std::size_t neuron = 0;
		        neuron < neuron_count; ++neuron)
		{
			for (std::size_t i = 0;
			        i < input_count; ++i)
			{
				weights[neuron][i] -=
				    learning_rate *
				    weight_gradients[neuron][i];
			}

			biases[neuron] -=
			    learning_rate * bias_gradients[neuron];
		}

		gradients_ready = false;
	}


	const std::vector<std::vector<double>>&
	                                    GetWeightGradients() const noexcept
	{
		return weight_gradients;
	}

	const std::vector<double>&
	GetBiasGradients() const noexcept
	{
		return bias_gradients;
	}

	double GetOutput(std::size_t neuron) const
	{
		if (neuron >= neuron_count)
		{
			throw std::out_of_range(
			    "Neuron index out of range");
		}

		return outputs[neuron];
	}

	const std::vector<double>& GetOutputs() const noexcept
	{
		return outputs;
	}

	const std::vector<double>& GetLastInputs() const noexcept
	{
		return last_inputs;
	}

	std::size_t InputCount() const noexcept
	{
		return input_count;
	}

	std::size_t NeuronCount() const noexcept
	{
		return neuron_count;
	}

	const std::vector<std::vector<double>>&
	                                    GetWeights() const noexcept
	{
		return weights;
	}

	const std::vector<double>&
	GetBiases() const noexcept
	{
		return biases;
	}
};
