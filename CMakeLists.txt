cmake_minimum_required(VERSION 4.4)
project(neural_net)

set(CMAKE_CXX_STANDARD 20)

add_executable(neural_net main.cpp
        Neuron.h
        NuralLayer.cpp
        NuralLayer.h
        Matmul.h
        LayerManager.cpp
        LayerManager.h
        MNIST.h
        ThreadPool.h
)
