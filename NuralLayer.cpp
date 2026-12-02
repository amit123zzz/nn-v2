//
// Created by ASUS on 11/26/2026.
//

#include "NuralLayer.h"
#include<cmath>
#include<random>
#include"Matmul.h"

NuralLayer::NuralLayer(const std::size_t neuron_count, const std::size_t input_size, const LayerType type):
    type_(type){
    const auto relu = [](const double x) {
        return std::max<double>(0.0, x);
    };

    neurons_.reserve(neuron_count);
    for (std::size_t i = 0; i < neuron_count; ++i) {
        neurons_.emplace_back(relu);
    }

    initializeWeightsAndBiases(input_size);

    if (type_ == LayerType::OUTPUT) {
        neurons_.clear();
    }
}

NuralLayer::NuralLayer(const std::size_t input_size, std::vector<Neuron> neurons):
    neurons_(std::move(neurons)), type_(LayerType::BASIC) {
    initializeWeightsAndBiases(input_size);
}

NuralLayer::NuralLayer(const std::size_t neuron_count, const std::size_t input_size, std::function<double(double)> actFn) :
    type_(LayerType::BASIC){
    neurons_.reserve(neuron_count);
    for (std::size_t i = 0; i < neuron_count; ++i) {
        neurons_.emplace_back(std::move(actFn));
    }

    initializeWeightsAndBiases(input_size);
}

void NuralLayer::execute(ThreadPool& pool, const std::vector<double> &input) {
    auto mat_out = matMul(pool, weights_, input);
    for (std::size_t i = 0; i < biases_.size(); ++i) {
        mat_out[i] += biases_[i];
    }
    outputs_.clear();

    if (type_ == LayerType::BASIC){
        outputs_.reserve(neurons_.size());
        for (std::size_t i = 0; i < neurons_.size(); ++i) {
            outputs_.emplace_back(neurons_[i].output(mat_out[i]));
        }
    }else {
        const auto output = softmax(mat_out);
        outputs_ = output;
    }
}

const std::vector<double>& NuralLayer::output() const {
    return outputs_;
}

void NuralLayer::initializeWeightsAndBiases(const std::size_t input_size) {
    std::vector<double> biases(neurons_.size(), 0.0);
    biases_ = std::move(biases);

    std::vector<std::vector<double>> weights(neurons_.size(),
        std::vector<double>(input_size));

    std::random_device rd;
    std::mt19937 gen(rd());

    const double std_dev = std::sqrt(2.0/static_cast<double>(input_size));
    std::normal_distribution<double> distribution(0.0, std_dev);

    for (auto& nrw : weights) {
        for (auto& w : nrw) {
            w = distribution(gen);
        }
    }

    weights_ = std::move(weights);
}
