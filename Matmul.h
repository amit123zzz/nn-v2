#pragma once
#include <vector>
#include<algorithm>
#include<cmath>
#include <execution>
#include <numeric>
#include <ranges>
#include"ThreadPool.h"
#include<iostream>

inline double dot_product(const std::vector<double>& input1, const std::vector<double>& input2) {
    double output = 0.0;
    for (std::size_t i = 0; i < input1.size(); ++i) {
        output += input1[i] * input2[i];
    }
    return output;
}


inline std::vector<double> matMul(const std::vector<std::vector<double>>& mat2D, const std::vector<double>& mat1D) {
    std::vector<double> output(mat2D.size());
    std::vector<std::size_t> indices(mat2D.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::for_each(std::execution::par, indices.begin(), indices.end(),
        [&](const std::size_t i) {
            output[i] = dot_product(mat2D[i], mat1D);
        });
    return output;
}

inline std::vector<double> matMul(ThreadPool& pool, const std::vector<std::vector<double>>& mat2D, const std::vector<double>& mat1D) {
    std::vector<double> output(mat2D.size());
    for (std::size_t i = 0; i < mat2D.size(); ++i) {
        pool.addTask([&, i]() {
            output[i] = dot_product(mat2D[i], mat1D);
        });
    }
    pool.executeAll();
    return output;
}

inline std::vector<double> matMul(const std::vector<double>& mat1D, const std::vector<std::vector<double>>& mat2D) {
    std::vector<double> output(mat2D[0].size());
    auto indices = std::views::iota(std::size_t{0}, mat2D[0].size());

    std::for_each(std::execution::par, indices.begin(), indices.end(),
        [&](const std::size_t i) {
            auto* ptr = mat1D.data();
            double accumulator = 0.0;
            for (std::size_t j = 0; j < mat2D.size(); ++j) {
                accumulator += mat2D[j][i] * *(ptr + j);
            }
            output[i] = accumulator;
        });

    return output;
}

inline std::vector<double> matMul(ThreadPool& pool, const std::vector<double>& mat1D, const std::vector<std::vector<double>>& mat2D) {
    std::vector<double> output(mat2D[0].size());

    for (std::size_t i = 0; i < mat2D[0].size(); ++i) {
        pool.addTask([&, i]() {
            double accumulator = 0.0;
            for (std::size_t j = 0; j < mat2D.size(); ++j) {
                accumulator += mat2D[j][i] * mat1D[j];
            }
            output[i] = accumulator;
        });
    }

    pool.executeAll();
    return output;
}

inline std::vector<std::vector<double>> matMul(const std::vector<double>& mat1, const std::vector<double>& mat2) {
    std::vector<std::vector<double>> output(
        mat1.size(), std::vector<double>(mat2.size())
    );

    if (const std::size_t count = mat1.size() * mat2.size(); count < 10000) {
        for (std::size_t i = 0; i < mat1.size(); ++i) {
            for (std::size_t j = 0; j < mat2.size(); ++j) {
                output[i][j] = mat1[i] * mat2[j];
            }
        }
    }else {
        std::vector<std::size_t> indices1(mat1.size());
        std::iota(indices1.begin(), indices1.end(), 0);
        std::vector<std::size_t> indices2(mat2.size());
        std::iota(indices2.begin(), indices2.end(), 0);

        std::for_each(std::execution::par, indices1.begin(), indices1.end(),
            [&](const std::size_t i) {
                for (std::size_t j = 0; j < mat2.size(); ++j) {
                    output[i][j] = mat1[i] * mat2[j];
                }
            });
    }

    return output;
}

inline std::vector<std::vector<double>> matMul(ThreadPool& pool, const std::vector<double>& mat1, const std::vector<double>& mat2) {
    std::vector<std::vector<double>> output(mat1.size(), std::vector<double>(mat2.size()));
    for (std::size_t i = 0; i < mat1.size(); ++i) {
        pool.addTask([&, i]() {
            auto& outputRow = output[i];
            for (std::size_t j = 0; j < mat2.size(); ++j) {
                outputRow[j] = mat1[i] * mat2[j];
            }
        });
    }
    pool.executeAll();
    return output;
}


inline std::vector<double> softmax(const std::vector<double>& input) {
    std::vector<double> output;
    output.reserve(input.size());

    const auto max = *std::ranges::max_element(input);
    double accumulator = 0.0;
    for (const auto& elm : input) {
        output.emplace_back(std::exp(elm - max));
        accumulator += output.back();
    }

    for (auto& elem : output) {
        elem /= accumulator;
    }

    return output;
}

inline std::vector<double> diffRelu(const std::vector<double>& input) {
    std::vector<double> output;
    output.reserve(input.size());
    for (const auto& elm : input) {
        output.emplace_back(elm > 0 ? 1.0 : 0.0);
    }
    return output;
}