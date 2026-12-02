// TIP neural network

#include<iostream>
#include"LayerManager.h"
#include"MNIST.h"
#include<random>
#include<string>
#include<format>
#include<chrono>

void trainModel(LayerManager& layerManager, const std::vector<std::vector<double>>& trainData,
    const std::vector<std::vector<double>>& trainLabel) {

    std::vector<std::size_t> indices;

    std::size_t batchCount = 0;
    std::size_t seenSamples = 0;

    indices.resize(trainData.size());
    std::iota(indices.begin(), indices.end(), 0);

    std::random_device _rd{};
    std::mt19937 _mt{ _rd() };
    std::ranges::shuffle(indices, _mt);

    constexpr std::size_t batch_size = 10;

    for (std::size_t i = 0; i < trainData.size(); i += batch_size) {
        double loss = 0;
        const std::size_t current_batch_size = std::min(batch_size, trainData.size() - i);
        for (std::size_t j = 0; j < current_batch_size; ++j) {
            const auto sampleIndex = indices[i + j];
            layerManager.setInputLayer(trainData[sampleIndex]);
            auto start = std::chrono::high_resolution_clock::now();
            layerManager.forward();
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
            std::cout << "Forward time : " << duration.count() << std::endl;
            loss += layerManager.calculateLoss(trainLabel[sampleIndex]);
            start = std::chrono::high_resolution_clock::now();
            layerManager.accumulateLossGradiant(trainLabel[sampleIndex]);
            seenSamples++;
            end = std::chrono::high_resolution_clock::now();
            duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
            std::cout << "Accumulate time : " << duration.count() << std::endl;
        }

        auto start = std::chrono::high_resolution_clock::now();
        layerManager.averageLossGradiant(batch_size);
        loss /= batch_size;
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        std::cout << "Average time : " << duration.count() << std::endl;

        if (constexpr std::size_t logInterval = 100; batchCount % logInterval == 0) {
            std::string _outStr = std::format(
                "Loss : {} [{} / {}]", loss, seenSamples,
                trainData.size());

            std::cout << _outStr << std::endl;
        }
        start = std::chrono::high_resolution_clock::now();
        layerManager.applyGradiant(0.001);
        end = std::chrono::high_resolution_clock::now();
        duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        std::cout << "Apply time : " << duration.count() << std::endl;
        batchCount++;
    }
}

int main() {
    std::cout << "Hello World!" << std::endl;

    const MNIST dataSet{ "E:/ML_TRAINING/train-images-idx3-ubyte",
    "E:/ML_TRAINING/train-labels.idx1-ubyte" };

    const MNIST test{"E:/ML_TRAINING/t10k-images.idx3-ubyte",
    "E:/ML_TRAINING/t10k-labels.idx1-ubyte"
    };

    const auto& data_set = dataSet.images();
    const auto& labels = dataSet.labels();

    LayerManager layerManager;
    layerManager.setInputLayer(data_set[0]);
    layerManager.addNuralLayer(800);
    layerManager.addNuralLayer(1024);
    layerManager.addNuralLayer(1024);
    layerManager.addNuralLayer(800);
    layerManager.addOutputLayer(10);

    const auto& test_set = test.images();
    const auto& test_labels = test.labels();

    int correct = 0;

    constexpr std::size_t epochs = 3;
    try {
        for (std::size_t i = 0; i < epochs; ++i) {
            std::cout << std::format("[Epoch: {} / {}] Training...", i, epochs) << std::endl;
            trainModel(layerManager, data_set, labels);
        }
    }catch (std::exception& e) {
        std::cerr << e.what() << std::endl;
    }

    for (std::size_t j = 0; j < 500; ++j) {
        layerManager.setInputLayer(test_set[j]);
        layerManager.forward();
        auto& prediction = layerManager.getOutput();
        std::cout << "Test : " << j << " ";
        const auto pred = std::ranges::max_element(prediction);
        auto pred_idx = std::ranges::distance(prediction.begin(), pred);

        const auto& label = std::ranges::max_element(test_labels[j]);
        auto label_idx = std::ranges::distance(test_labels[j].begin(), label);

        std::cout << "prediction : " << pred_idx << " " << "label : " << label_idx << std::endl;
        if (pred_idx == label_idx) {
            correct++;
        }
    }

    std::cout << "Accuracy : " << (static_cast<float>(correct) / 500.0) * 100.0 << "%" << std::endl;

    return 0;
}