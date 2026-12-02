#pragma once
#include<vector>
#include<cstdint>
#include<string>
#include<fstream>
#include<algorithm>
#include<filesystem>
#include <iostream>
#include <execution>

enum class Group {
    ZERO, ONE, TWO, THREE, FOUR, FIVE, SIX, SEVEN, EIGHT, NINE
};

class MNIST {
public:
    MNIST(const std::string& dataset_path, const std::string& label_path) {
		readDataSet(dataset_path);
    	readMNISTLabels(label_path);

    	std::cout << "Dataset size : " << images_.size() << std::endl;
    	std::cout << "Image size : " << images_[0].size() << std::endl;
    	std::cout << "Label size : " << labels_.size() << std::endl;
    }

	[[nodiscard]] const std::vector<std::vector<double>>& images() const {return images_;}
	[[nodiscard]] const std::vector<std::vector<double>>& labels() const {return labels_;}

private:
    std::vector<std::vector<double>> images_; // a single strip of image data
    std::vector<std::vector<double>> labels_;

    void readDataSet(const std::string& dataset_path) {
        std::fstream _file{ dataset_path, std::ios::in | std::ios::binary };
		if (!_file) {
			std::cout << "Could not open file: " << dataset_path << std::endl;
			return;
		}

        std::int32_t _arr[4]{};

		_file.read(reinterpret_cast<char*>(_arr), 4 * sizeof(std::int32_t));

        if (const std::int32_t _magicNumber = reverseInt(_arr[0]); _magicNumber != 2051) {
			std::cout << "MNIST ERROR: MagicNumber is not 2051" << std::endl;
		}

		const std::int32_t _numberOfImages = reverseInt(_arr[1]);
		const std::int32_t _rows = reverseInt(_arr[2]);
		const std::int32_t _columns = reverseInt(_arr[3]);

		const std::size_t _pixelAmount = static_cast<std::size_t>(_numberOfImages) * _rows * _columns;
		std::vector<unsigned char> _buffer(_pixelAmount);
		_file.read(reinterpret_cast<char*>(_buffer.data()), _pixelAmount);

		images_.resize(_numberOfImages);

		std::vector<std::size_t> indices(_numberOfImages);
		std::iota(indices.begin(), indices.end(), 0);

		const std::size_t _imageSize = static_cast<std::size_t>(_rows) * _columns;

		// Parallelize processing across all CPU cores
		std::for_each(std::execution::par, indices.begin(), indices.end(), [&](std::size_t i) {

			// Calculate exactly where this image's chunk starts in the bulk buffer
			const std::size_t imageStartIdx = i * _imageSize;

			std::vector<double> _image(_imageSize);
			std::transform(
				_buffer.begin() + imageStartIdx,
				_buffer.begin() + imageStartIdx + _imageSize,
				_image.begin(),
				[](auto c) {
					return static_cast<double>(convertToFloat(c));
				}
				);

			images_[i] = std::move(_image);
		});
    }

	void readMNISTLabels(const std::string& path)
    {
    	std::ifstream _file{ path, std::ios::in | std::ios::binary };
    	if (!_file) {
			std::cout << "Could not open file: " << path << std::endl;
    		return;
    	}

    	std::int32_t _arr[2]{};
    	_file.read(reinterpret_cast<char*>(_arr), 2 * sizeof(std::int32_t));

	    if (const std::int32_t _magicNumber = reverseInt(_arr[0]); _magicNumber != 2049) {
    		std::cout << "MNIST ERROR: MagicNumber is not 2049" << std::endl;
	    	return;
    	}

    	const std::int32_t _numOfItems = reverseInt(_arr[1]);

    	// 1. Allocate a temporary buffer to hold the 1-byte raw labels
    	std::vector<unsigned char> tempBuffer(_numOfItems);
    	_file.read(reinterpret_cast<char*>(tempBuffer.data()), _numOfItems);

    	labels_ = std::vector<std::vector<double>>(_numOfItems, std::vector<double>(10, 0.0));

    	for (std::size_t i = 0; i < _numOfItems; ++i) {
    		const auto correct = static_cast<std::int32_t>(tempBuffer[i]);
    		labels_[i][correct] = 1.0;
    	}
    }

	static std::int32_t reverseInt(const std::int32_t num)
    {
	    const unsigned char _c1 = num & 255;
    	const unsigned char _c2 = (num >> 8) & 255;
    	const unsigned char _c3 = (num >> 16) & 255;
    	const unsigned char _c4 = (num >> 24) & 255;

    	return (static_cast<std::int32_t>(_c1) << 24) + (static_cast<std::int32_t>(_c2) << 16) + (static_cast<std::int32_t>(_c3) << 8) +
			static_cast<std::int32_t>(_c4);
    }

	static float convertToFloat(const unsigned char c)
    {
    	return static_cast<float>(c) / 255.0f;
    }
};