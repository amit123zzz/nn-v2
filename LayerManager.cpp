#include "LayerManager.h"

#include <chrono>

#include "Matmul.h"

void LayerManager::setInputLayer(const std::vector<double>& inputData) {
    inputData_= inputData;
}

void LayerManager::addNuralLayer(std::size_t neuron_count) {
    std::size_t input_size = inputData_.size();
    if (!layers_.empty()) {
        input_size = layers_.back().slotCount();
    }
    layers_.emplace_back(neuron_count, input_size);
    weightGradiant_.emplace_back(neuron_count, std::vector<double>(input_size, 0.0));
    biasGradiant_.emplace_back(neuron_count, 0.0);
}
void LayerManager::addNuralLayer(std::vector<Neuron> neuron_cluster) {
    std::size_t input_size = inputData_.size();
    if (!layers_.empty()) {
        input_size = layers_.back().slotCount();
    }
    layers_.emplace_back(input_size, std::move(neuron_cluster));
    weightGradiant_.emplace_back(layers_.back().slotCount(), std::vector<double>(input_size, 0.0));
    biasGradiant_.emplace_back(neuron_cluster.size(), 0.0);

}
void LayerManager::addNuralLayer(std::size_t neuron_count, std::function<double(double)> actFn) {
    std::size_t input_size = inputData_.size();
    if (!layers_.empty()) {
        input_size = layers_.back().slotCount();
    }
    layers_.emplace_back(neuron_count, input_size, std::move(actFn));
    weightGradiant_.emplace_back(neuron_count, std::vector<double>(input_size, 0.0));
    biasGradiant_.emplace_back(neuron_count, 0.0);
}

void LayerManager::addOutputLayer(std::size_t neuron_count) {
    std::size_t input_size = inputData_.size();
    if (!layers_.empty()) {
        input_size = layers_.back().slotCount();
    }
    layers_.emplace_back(neuron_count, input_size, LayerType::OUTPUT);
    weightGradiant_.emplace_back(neuron_count, std::vector<double>(input_size, 0.0));
    biasGradiant_.emplace_back(neuron_count, 0.0);
}

void LayerManager::forward() {
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        if (i == 0) {
            layers_[i].execute(threadPool_, inputData_);
        }else {
            layers_[i].execute(threadPool_, layers_[i-1].output());
        }
    }
}

void LayerManager::backward(const std::vector<double>& label, const double learning_rate) {
    // we used cross entropy loss
    std::vector<double> delta;
    std::vector<double> input;

     for (int i = static_cast<int>(layers_.size()) - 1; i >= 0 ; --i) {
         if (i == layers_.size() - 1) {
             delta.clear();
             delta.reserve(label.size());
             auto& prediction = layers_[i].output();
             for (std::size_t j = 0; j < label.size(); ++j) {
                 delta.emplace_back(prediction[j] - label[j]);
             }
         }
         else {
             delta = matMul(threadPool_, delta, layers_[i+1].weights());
             auto diff = diffRelu(layers_[i].output());
             for (std::size_t j = 0; j < delta.size(); ++j) {
                 delta[j] *= diff[j];
             }
         }

         if (i == 0) {
             input = inputData_;
         }else {
             input = layers_[i-1].output();
         }

         auto dw = matMul(threadPool_, delta, input);

         auto& weights = layers_[i].weights();
         for (std::size_t j = 0; j < weights.size(); ++j) {
             threadPool_.addTask([&, j]() {
                 for (std::size_t k = 0; k < weights[j].size(); ++k) {
                     weights[j][k] -= learning_rate * dw[j][k];
                 }
             });
         }
         threadPool_.executeAll();

         auto& biases = layers_[i].biases();
         for (std::size_t j = 0; j < biases.size(); ++j) {
             biases[j] -= learning_rate * delta[j];
         }
     }
}

void LayerManager::accumulateLossGradiant(const std::vector<double>& label) {
    std::vector<double> delta;
    for (int i = static_cast<int>(layers_.size()) - 1; i >= 0; --i) {
        const auto& input = (i == 0)
                    ? inputData_
                    : layers_[i-1].output();
        auto& output = layers_[i].output();
        std::vector<double> newDelta(weightGradiant_[i].size());
        const auto* inputPtr = input.data();
        const auto inputSize = input.size();
        for (std::size_t j = 0; j < weightGradiant_[i].size(); ++j) {
            threadPool_.addTask([&, i, j, inputPtr, inputSize]() {
                double deltaValue = 0.0;
                if (i == layers_.size() - 1) {
                    deltaValue = output[j] - label[j];
                }
                else if (output[j] > 0.0){
                    auto& mat2D = layers_[i+1].weights();
                    for (std::size_t k = 0; k < mat2D.size(); ++k) {
                        deltaValue += mat2D[k][j] * delta[k];
                    }
                }
                newDelta[j] = deltaValue;
                if (deltaValue == 0.0) {return;}
                auto& weights = weightGradiant_[i][j];
                for (std::size_t k = 0; k < inputSize; ++k) {
                    weights[k] += (deltaValue * inputPtr[k]);
                }
                biasGradiant_[i][j] += deltaValue;
            });
        }

        threadPool_.executeAll();
        delta.swap(newDelta);
    }
}

void LayerManager::averageLossGradiant(const std::size_t count) {
    if (count == 0) {return;}
    const double inv = 1.0/static_cast<double>(count);

    for (std::size_t i = 0; i < weightGradiant_.size(); ++i) {
        for (std::size_t j = 0; j < weightGradiant_[i].size(); ++j) {
            threadPool_.addTask([&, i, j]() {
                for (auto& grad = weightGradiant_[i][j];
                    auto& elem : grad) {
                    elem *= inv;
                }
                biasGradiant_[i][j] *= inv;
            });
        }
    }

    threadPool_.executeAll();
}

void LayerManager::applyGradiant(const double learning_rate) {
    for (std::size_t i = 0; i < layers_.size(); ++i) {

        for (std::size_t j = 0; j < weightGradiant_[i].size(); ++j) {

            threadPool_.addTask([this, i, j, learning_rate]() {
                auto& weightRow = layers_[i].weights()[j];
                auto& gradRow = weightGradiant_[i][j];
                auto& biases = layers_[i].biases();
                auto& biasGrad = biasGradiant_[i];

                const std::size_t count = gradRow.size();

                for (std::size_t k = 0; k < count; ++k) {
                    weightRow[k] -= learning_rate * gradRow[k];
                    gradRow[k] = 0.0;
                }

                biases[j] -= learning_rate * biasGrad[j];
                biasGrad[j] = 0.0;
            });
        }
    }

    threadPool_.executeAll();
}

double LayerManager::calculateLoss(const std::vector<double> &label) const {
    double loss = 0;
    auto& pred = layers_.back().output();
    for (std::size_t j = 0; j < label.size(); ++j) {
        loss += (-label[j] * std::log(pred[j]));
    }
    return loss;
}
