#pragma once

#include"NuralLayer.h"
#include <vector>
#include"ThreadPool.h"

class LayerManager {
public:
    LayerManager() :
        threadPool_(12){
    }

    void setInputLayer(const std::vector<double>& inputData);

    void addNuralLayer(std::size_t neuron_count);
    void addNuralLayer(std::vector<Neuron> neuron_cluster);
    void addNuralLayer(std::size_t neuron_count, std::function<double(double)> actFn);

    void addOutputLayer(std::size_t neuron_count);

    void forward();
    void backward(const std::vector<double>& label, double learning_rate);

    void accumulateLossGradiant(const std::vector<double>& label);
    void averageLossGradiant(std::size_t count);
    void applyGradiant(double learning_rate);

    [[nodiscard]] double calculateLoss(const std::vector<double>& label) const;

    [[nodiscard]] const std::vector<double>& getOutput() const {return layers_.back().output();}

private:
    ThreadPool threadPool_;
    std::vector<double> inputData_;
    std::vector<NuralLayer> layers_;
    std::vector<std::vector<std::vector<double>>> weightGradiant_;
    std::vector<std::vector<double>> biasGradiant_;
};