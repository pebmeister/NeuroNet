
#pragma once

#include <vector>
#include <cstddef>
#include <random>

#include "InputLayer.h"
#include "HiddenLayer.h"
#include "OutputLayer.h"
#include "Loss.h"

class NeuralNetwork
{
private:
	InputLayer input_layer;
	HiddenLayer hidden_layer;
	OutputLayer output_layer;

public:
	explicit NeuralNetwork(
	    std::size_t input_count,
	    std::size_t hidden_neurons,
	    std::size_t output_neurons,
	    unsigned int hidden_seed = std::random_device{}(),
	    unsigned int output_seed = std::random_device{}())
		: input_layer(input_count),
		  hidden_layer(
		      input_count,
		      hidden_neurons,
		      hidden_seed),
		  output_layer(
		      hidden_neurons,
		      output_neurons,
		      output_seed)
	{
	}

	std::vector<double> Predict(
	    const std::vector<double>& inputs)
	{
		const auto& outputs = Forward(inputs);
		return outputs;
	}

	const std::vector<double>& Forward(
	    const std::vector<double>& inputs)
	{
		const auto& input_values =
		    input_layer.Forward(inputs);

		const auto& hidden_values =
		    hidden_layer.Forward(input_values);

		return output_layer.Forward(hidden_values);
	}

	void UpdateWeights(double learning_rate)
	{
		hidden_layer.UpdateWeights(learning_rate);
		output_layer.UpdateWeights(learning_rate);
	}

	const std::vector<double>& GetOutputs() const noexcept
	{
		return output_layer.GetOutputs();
	}


	double TrainOne(
	    const std::vector<double>& inputs,
	    const std::vector<double>& targets,
	    double learning_rate)
	{
		// 1. Forward pass
		const auto& predictions = Forward(inputs);

		// 2. Measure loss before the update
		const double loss =
		    Loss::MeanSquaredError(predictions, targets);

		// 3. Calculate output deltas
		const auto output_deltas =
		    Loss::CalculateOutputDeltas(predictions, targets);

		// 4. Calculate hidden deltas BEFORE changing output weights
		const auto hidden_deltas =
		    CalculateHiddenDeltas(output_deltas);

		// 5. Calculate gradients for both layers
		CalculateOutputGradients(output_deltas);
		CalculateHiddenGradients(hidden_deltas);

		// 6. Update both layers
		hidden_layer.UpdateWeights(learning_rate);
		output_layer.UpdateWeights(learning_rate);

		return loss;
	}

	std::size_t InputCount() const noexcept
	{
		return input_layer.Size();
	}

	std::size_t HiddenNeuronCount() const noexcept
	{
		return hidden_layer.NeuronCount();
	}

	std::size_t OutputCount() const noexcept
	{
		return output_layer.NeuronCount();
	}


	void CalculateOutputGradients(
	    const std::vector<double>& deltas)
	{
		output_layer.CalculateGradients(deltas);
	}

	const std::vector<std::vector<double>>&
	                                    GetOutputWeightGradients() const noexcept
	{
		return output_layer.GetWeightGradients();
	}

	const std::vector<double>&
	GetOutputBiasGradients() const noexcept
	{
		return output_layer.GetBiasGradients();
	}


	void UpdateOutputWeights(double learning_rate)
	{
		output_layer.UpdateWeights(learning_rate);
	}

	std::vector<double> CalculateHiddenDeltas(
	    const std::vector<double>& output_deltas) const
	{
		return output_layer.CalculateHiddenDeltas(output_deltas);
	}

	void CalculateHiddenGradients(
	    const std::vector<double>& deltas)
	{
		hidden_layer.CalculateGradients(deltas);
	}

	const std::vector<std::vector<double>>&
	                                    GetHiddenWeightGradients() const noexcept
	{
		return hidden_layer.GetWeightGradients();
	}

	const std::vector<double>&
	GetHiddenBiasGradients() const noexcept
	{
		return hidden_layer.GetBiasGradients();
	}

	const std::vector<double>&
	GetHiddenOutputs() const noexcept
	{
		return hidden_layer.GetOutputs();
	}

	const std::vector<std::vector<double>>&
	                                    GetHiddenWeights() const noexcept
	{
		return hidden_layer.GetWeights();
	}

	const std::vector<double>&
	GetHiddenBiases() const noexcept
	{
		return hidden_layer.GetBiases();
	}

	const std::vector<std::vector<double>>&
	                                    GetOutputWeights() const noexcept
	{
		return output_layer.GetWeights();
	}

	const std::vector<double>&
	GetOutputBiases() const noexcept
	{
		return output_layer.GetBiases();
	}
};
