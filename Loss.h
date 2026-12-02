
#pragma once

#include <vector>
#include <cstddef>
#include <stdexcept>
#include <cmath>

class Loss
{
public:
	static double MeanSquaredError(
	    const std::vector<double>& predictions,
	    const std::vector<double>& targets)
	{
		if (predictions.empty())
		{
			throw std::invalid_argument(
			    "Predictions cannot be empty");
		}

		if (predictions.size() != targets.size())
		{
			throw std::invalid_argument(
			    "Predictions and targets must have the same size");
		}

		double sum = 0.0;

		for (std::size_t i = 0;
		        i < predictions.size(); ++i)
		{
			if (!std::isfinite(predictions[i]) ||
			        !std::isfinite(targets[i]))
			{
				throw std::invalid_argument(
				    "Predictions and targets must be finite");
			}

			const double error =
			    predictions[i] - targets[i];

			sum += error * error;
		}

		return sum /
		       static_cast<double>(predictions.size());
	}


	static std::vector<double> CalculateOutputDeltas(
	    const std::vector<double>& predictions,
	    const std::vector<double>& targets)
	{
		if (predictions.empty())
		{
			throw std::invalid_argument(
			    "Predictions cannot be empty");
		}

		if (predictions.size() != targets.size())
		{
			throw std::invalid_argument(
			    "Predictions and targets must have the same size");
		}

		const double scale =
		    2.0 / static_cast<double>(predictions.size());

		std::vector<double> deltas(predictions.size());

		for (std::size_t i = 0;
		        i < predictions.size(); ++i)
		{
			if (!std::isfinite(predictions[i]) ||
			        !std::isfinite(targets[i]))
			{
				throw std::invalid_argument(
				    "Predictions and targets must be finite");
			}

			const double prediction = predictions[i];
			const double error = prediction - targets[i];

			// Derivative of MSE combined with sigmoid derivative
			deltas[i] =
			    scale *
			    error *
			    prediction *
			    (1.0 - prediction);
		}

		return deltas;
	}
};

