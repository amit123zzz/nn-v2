//
// Created by ASUS on 11/26/2026.
//

#ifndef NEURAL_NET_NURALLAYER_H
#define NEURAL_NET_NURALLAYER_H

#include"Neuron.h"
#include<vector>
#include<cstdint>
#include "ThreadPool.h"

enum class LayerType {
    BASIC,
    OUTPUT
};

class NuralLayer {
public:
    NuralLayer(std::size_t neuron_count, std::size_t input_size, LayerType type = LayerType::BASIC);
    NuralLayer(std::size_t input_size, std::vector<Neuron> neurons);
    NuralLayer(std::size_t neuron_count, std::size_t input_size, std::function<double(double)> actFn);

    void execute(ThreadPool& pool, const std::vector<double>& input);

    [[nodiscard]] const std::vector<double>& output() const;
    [[nodiscard]] std::size_t slotCount() const {return neurons_.size();}
    [[nodiscard]] const std::vector<std::vector<double>>& weights() const {return weights_;}
    [[nodiscard]] const std::vector<double>& biases() const {return biases_;}
    [[nodiscard]] std::vector<std::vector<double>>& weights() {return weights_;}
    [[nodiscard]] std::vector<double>& biases() {return biases_;}

private:
    std::vector<Neuron> neurons_;

    // line generator
    std::vector<std::vector<double>> weights_;
    std::vector<double> biases_;

    // output
    std::vector<double> outputs_;

    LayerType type_;

private:
    void initializeWeightsAndBiases(std::size_t input_size);
};


#endif //NEURAL_NET_NURALLAYER_H
