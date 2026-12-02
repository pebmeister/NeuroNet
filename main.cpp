
#include <iostream>
#include <vector>
#include <exception>

#include "NeuralNetwork.h"
#include "Loss.h"

struct TrainingExample
{
	std::vector<double> inputs;
	std::vector<double> targets;
};

int main()
{
	try
	{
		// Four examples that teach the network XOR.
		const std::vector<TrainingExample> training_data = {
			{{0.0, 0.0}, {0.0}},
			{{0.0, 1.0}, {1.0}},
			{{1.0, 0.0}, {1.0}},
			{{1.0, 1.0}, {0.0}}
		};

		// Two inputs, four hidden neurons, one output.
		NeuralNetwork network(2, 4, 1, 12345, 54321);

		const double learning_rate = 0.1;
		const int epochs = 10000;

		std::cout << "Training XOR network...\n\n";

		// Train on all four examples during every epoch.
		for (int epoch = 1; epoch <= epochs; ++epoch)
		{
			double total_loss = 0.0;

			for (const auto& example : training_data)
			{
				total_loss += network.TrainOne(
				                  example.inputs,
				                  example.targets,
				                  learning_rate);
			}

			const double average_loss =
			    total_loss / training_data.size();

			if (epoch == 1 || epoch % 1000 == 0)
			{
				std::cout << "Epoch "
				          << epoch
				          << " | Average loss: "
				          << average_loss << '\n';
			}
		}

		// Test the trained network on all four examples.
		std::cout << "\nTraining complete.\n";


		std::cout << "\nTesting independent predictions:\n";

		const auto first = network.Predict({0.0, 1.0});
		const auto second = network.Predict({1.0, 0.0});

		std::cout << "First prediction:  " << first[0] << '\n';
		std::cout << "Second prediction: " << second[0] << '\n';


		std::cout << "XOR results:\n\n";

		for (const auto& example : training_data)
		{
			const auto& outputs =
			    network.Predict(example.inputs);

			std::cout << example.inputs[0]
			          << " XOR "
			          << example.inputs[1]
			          << " = " << outputs[0]
			          << " (expected "
			          << example.targets[0] << ")\n";
		}


		// Save the output weights before prediction.
		const auto weights_before = network.GetOutputWeights();
		const auto biases_before = network.GetOutputBiases();

		// Make a prediction.
		const std::vector<double> test_input = {0.0, 1.0};
		network.Predict(test_input);

		// Check that the parameters have not changed.
		const auto& weights_after = network.GetOutputWeights();
		const auto& biases_after = network.GetOutputBiases();

		bool unchanged = (weights_before == weights_after)
		                 && (biases_before == biases_after);

		std::cout << "Prediction changed learned parameters: "
		          << (unchanged ? "No" : "YES!")
		          << '\n';


		std::cout << "Hidden neuron activations for each XOR input:\n\n";

		for (const auto& example : training_data)
		{
			network.Predict(example.inputs);

			const auto& hidden_outputs = network.GetHiddenOutputs();

			std::cout << "Input ("
			          << example.inputs[0] << ", "
			          << example.inputs[1] << "): ";

			for (std::size_t neuron = 0;
			        neuron < hidden_outputs.size();
			        ++neuron)
			{
				std::cout << hidden_outputs[neuron];

				if (neuron + 1 < hidden_outputs.size())
					std::cout << ", ";
			}

			std::cout << '\n';
		}

		// Display the hidden layer's learned parameters.
		std::cout << "\nHidden layer weights and biases:\n";

		const auto& hidden_weights = network.GetHiddenWeights();
		const auto& hidden_biases = network.GetHiddenBiases();

		for (std::size_t neuron = 0;
		        neuron < hidden_weights.size();
		        ++neuron)
		{
			std::cout << "Hidden neuron " << neuron << ":\n";

			for (std::size_t input = 0;
			        input < hidden_weights[neuron].size();
			        ++input)
			{
				std::cout << "  Weight " << input << ": "
				          << hidden_weights[neuron][input] << '\n';
			}

			std::cout << "  Bias: "
			          << hidden_biases[neuron] << "\n\n";
		}

		// Display the output layer's learned parameters.
		std::cout << "Output layer weights and biases:\n";

		const auto& output_weights = network.GetOutputWeights();
		const auto& output_biases = network.GetOutputBiases();

		for (std::size_t neuron = 0;
		        neuron < output_weights.size();
		        ++neuron)
		{
			std::cout << "Output neuron " << neuron << ":\n";

			for (std::size_t input = 0;
			        input < output_weights[neuron].size();
			        ++input)
			{
				std::cout << "  Weight from hidden neuron "
				          << input << ": "
				          << output_weights[neuron][input] << '\n';
			}

			std::cout << "  Bias: "
			          << output_biases[neuron] << "\n\n";
		}

		std::cout << "\nOutput neuron calculation:\n\n";

		for (const auto& example : training_data)
		{
			network.Predict(example.inputs);

			const auto& hidden_outputs = network.GetHiddenOutputs();

			double sum = output_biases[0];

			for (std::size_t i = 0; i < hidden_outputs.size(); ++i)
			{
				sum += output_weights[0][i] * hidden_outputs[i];
			}

			std::cout << "Input ("
			          << example.inputs[0] << ", "
			          << example.inputs[1] << ")"
			          << " | Weighted sum: " << sum
			          << " | Sigmoid: "
			          << network.GetOutputs()[0]
			          << '\n';
		}
	}
	catch (const std::exception& ex)
	{
		std::cerr << "Error: " << ex.what() << '\n';
		return 1;
	}

	return 0;
}
