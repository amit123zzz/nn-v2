//
// Created by ASUS on 11/26/2026.
//

#ifndef NEURAL_NET_NEURON_H
#define NEURAL_NET_NEURON_H

#include<functional>

class Neuron {
public:
    explicit Neuron(std::function<double(double)> fn):
        activationFn_(std::move(fn)) {
    }

    [[nodiscard]] double output(const double input) const{
        return activationFn_(input);
    }

private:
    std::function<double(double)> activationFn_;
};

#endif //NEURAL_NET_NEURON_H
