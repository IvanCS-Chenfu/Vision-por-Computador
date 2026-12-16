#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

constexpr double kPi = 3.14159265358979323846;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

cv::Mat makeGrating(int height, int width, int fx, int fy) {
    cv::Mat image(height, width, CV_32F);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const double argument = 2.0 * kPi * (fx * x / static_cast<double>(width) +
                                                  fy * y / static_cast<double>(height));
            image.at<float>(y, x) = static_cast<float>(127.5 + 105.0 * std::cos(argument));
        }
    }
    return image;
}

void fftShift(cv::Mat& matrix) {
    require(matrix.rows % 2 == 0 && matrix.cols % 2 == 0,
            "La demostración de centrado requiere dimensiones pares");
    const int cx = matrix.cols / 2;
    const int cy = matrix.rows / 2;
    cv::Mat q0(matrix, cv::Rect(0, 0, cx, cy));
    cv::Mat q1(matrix, cv::Rect(cx, 0, cx, cy));
    cv::Mat q2(matrix, cv::Rect(0, cy, cx, cy));
    cv::Mat q3(matrix, cv::Rect(cx, cy, cx, cy));
    cv::Mat temporary;
    q0.copyTo(temporary);
    q3.copyTo(q0);
    temporary.copyTo(q3);
    q1.copyTo(temporary);
    q2.copyTo(q1);
    temporary.copyTo(q2);
}

cv::Mat forwardShifted(const cv::Mat& image) {
    cv::Mat spectrum;
    cv::dft(image, spectrum, cv::DFT_COMPLEX_OUTPUT);
    fftShift(spectrum);
    return spectrum;
}

cv::Mat inverseShifted(const cv::Mat& shiftedSpectrum) {
    cv::Mat spectrum = shiftedSpectrum.clone();
    fftShift(spectrum);
    cv::Mat image;
    cv::idft(spectrum, image, cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);
    return image;
}

cv::Mat logMagnitude(const cv::Mat& spectrum) {
    std::vector<cv::Mat> channels;
    cv::split(spectrum, channels);
    cv::Mat magnitude;
    cv::magnitude(channels[0], channels[1], magnitude);
    cv::log(magnitude + 1.0F, magnitude);
    return magnitude;
}

cv::Point peakOffset(const cv::Mat& image) {
    cv::Mat spectrum = forwardShifted(image);
    cv::Mat magnitude = logMagnitude(spectrum);
    const cv::Point center(magnitude.cols / 2, magnitude.rows / 2);
    magnitude.at<float>(center.y, center.x) = 0.0F;
    cv::Point location;
    cv::minMaxLoc(magnitude, nullptr, nullptr, nullptr, &location);
    return cv::Point(location.x - center.x, location.y - center.y);
}

cv::Mat makeScene(int height = 256, int width = 320) {
    cv::Mat scene(height, width, CV_32F);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            scene.at<float>(y, x) = static_cast<float>(92 + 0.11 * x + 0.07 * y +
                10 * std::sin(x / 46.0) * std::cos(y / 53.0));
        }
    }
    cv::rectangle(scene, cv::Point(34, 36), cv::Point(132, 212), cv::Scalar(184), 3);
    cv::rectangle(scene, cv::Point(61, 69), cv::Point(105, 156), cv::Scalar(64), -1);
    cv::circle(scene, cv::Point(234, 98), 39, cv::Scalar(219), 3);
    cv::line(scene, cv::Point(181, 190), cv::Point(282, 190), cv::Scalar(48), 5);
    return scene;
}

cv::Mat makeNotchMask(cv::Size size, int fy, int fx, float sigma) {
    const int cy = size.height / 2;
    const int cx = size.width / 2;
    cv::Mat mask(size, CV_32F);
    for (int y = 0; y < size.height; ++y) {
        for (int x = 0; x < size.width; ++x) {
            float value = 1.0F;
            for (const cv::Point peak : {cv::Point(cx + fx, cy + fy), cv::Point(cx - fx, cy - fy)}) {
                const float dx = static_cast<float>(x - peak.x);
                const float dy = static_cast<float>(y - peak.y);
                const float distanceSquared = dx * dx + dy * dy;
                value *= 1.0F - std::exp(-distanceSquared / (2.0F * sigma * sigma));
            }
            mask.at<float>(y, x) = value;
        }
    }
    return mask;
}

cv::Mat applyMask(const cv::Mat& spectrum, const cv::Mat& mask) {
    std::vector<cv::Mat> channels;
    cv::split(spectrum, channels);
    cv::multiply(channels[0], mask, channels[0]);
    cv::multiply(channels[1], mask, channels[1]);
    cv::Mat filtered;
    cv::merge(channels, filtered);
    return filtered;
}

double rmse(const cv::Mat& first, const cv::Mat& second) {
    cv::Mat difference;
    cv::absdiff(first, second, difference);
    return cv::norm(difference, cv::NORM_L2) / std::sqrt(static_cast<double>(first.total()));
}

double peakMagnitude(const cv::Mat& spectrum, int fy, int fx) {
    const cv::Point center(spectrum.cols / 2, spectrum.rows / 2);
    const cv::Vec2f value = spectrum.at<cv::Vec2f>(center.y + fy, center.x + fx);
    return std::hypot(value[0], value[1]);
}

}  // namespace

int main() {
    try {
        const cv::Mat lowGrating = makeGrating(256, 320, 4, 0);
        const cv::Mat highGrating = makeGrating(256, 320, 20, 0);
        const cv::Point lowPeak = peakOffset(lowGrating);
        const cv::Point highPeak = peakOffset(highGrating);
        require(std::abs(lowPeak.x) == 4 && lowPeak.y == 0,
                "El espectro no localizó la frecuencia baja esperada");
        require(std::abs(highPeak.x) == 20 && highPeak.y == 0,
                "El espectro no localizó la frecuencia alta esperada");

        const cv::Mat clean = makeScene();
        const cv::Mat cleanSpectrum = forwardShifted(clean);
        const cv::Mat reconstruction = inverseShifted(cleanSpectrum);
        cv::Mat roundTripDifference;
        cv::absdiff(clean, reconstruction, roundTripDifference);
        double roundTripError = 0.0;
        cv::minMaxLoc(roundTripDifference, nullptr, &roundTripError);
        require(roundTripError < 1e-3, "DFT/IDFT sin filtro no reconstruyó la entrada");

        constexpr int fy = 13;
        constexpr int fx = 19;
        cv::Mat corrupted = clean.clone();
        for (int y = 0; y < corrupted.rows; ++y) {
            for (int x = 0; x < corrupted.cols; ++x) {
                const double argument = 2.0 * kPi * (fx * x / static_cast<double>(corrupted.cols) +
                                                      fy * y / static_cast<double>(corrupted.rows)) + 0.4;
                corrupted.at<float>(y, x) += static_cast<float>(27.0 * std::cos(argument));
            }
        }
        const cv::Mat noisySpectrum = forwardShifted(corrupted);
        const cv::Mat notch = makeNotchMask(clean.size(), fy, fx, 1.8F);
        const cv::Mat filteredSpectrum = applyMask(noisySpectrum, notch);
        const cv::Mat filtered = inverseShifted(filteredSpectrum);
        const double noisyError = rmse(clean, corrupted);
        const double notchError = rmse(clean, filtered);
        const double attenuation = peakMagnitude(filteredSpectrum, fy, fx) /
                                   std::max(peakMagnitude(noisySpectrum, fy, fx), 1e-9);
        require(attenuation < 0.05, "La máscara notch no atenuó el pico esperado");
        require(notchError < noisyError, "El notch no redujo el error respecto a la escena limpia");

        cv::Mat spatialGaussian;
        cv::GaussianBlur(corrupted, spatialGaussian, cv::Size(9, 9), 1.4,
                         1.4, cv::BORDER_REFLECT_101);
        const double gaussianError = rmse(clean, spatialGaussian);

        cv::Mat edge(clean.size(), CV_32F, cv::Scalar(58));
        edge(cv::Rect(edge.cols / 2, 0, edge.cols / 2, edge.rows)).setTo(194);
        const cv::Mat edgeSpectrum = forwardShifted(edge);
        cv::Mat idealMask(edge.size(), CV_32F);
        cv::Mat gaussianMask(edge.size(), CV_32F);
        const float cutoff = 24.0F;
        for (int y = 0; y < edge.rows; ++y) {
            for (int x = 0; x < edge.cols; ++x) {
                const float dx = static_cast<float>(x - edge.cols / 2);
                const float dy = static_cast<float>(y - edge.rows / 2);
                const float radiusSquared = dx * dx + dy * dy;
                idealMask.at<float>(y, x) = radiusSquared <= cutoff * cutoff ? 1.0F : 0.0F;
                gaussianMask.at<float>(y, x) =
                    std::exp(-radiusSquared / (2.0F * (cutoff / 1.8F) * (cutoff / 1.8F)));
            }
        }
        const cv::Mat ideal = inverseShifted(applyMask(edgeSpectrum, idealMask));
        const cv::Mat gaussian = inverseShifted(applyMask(edgeSpectrum, gaussianMask));
        double idealMinimum = 0.0, idealMaximum = 0.0;
        double gaussianMinimum = 0.0, gaussianMaximum = 0.0;
        cv::minMaxLoc(ideal, &idealMinimum, &idealMaximum);
        cv::minMaxLoc(gaussian, &gaussianMinimum, &gaussianMaximum);
        const double idealOvershoot = std::max({idealMaximum - 194.0, 58.0 - idealMinimum, 0.0});
        const double gaussianOvershoot = std::max({gaussianMaximum - 194.0, 58.0 - gaussianMinimum, 0.0});
        require(idealOvershoot > gaussianOvershoot + 0.5,
                "No se observó mayor ringing con el corte ideal");

        std::cout << "OK: picos de rejilla para patrones de frecuencia baja/alta: "
                  << lowPeak << " / " << highPeak << '\n';
        std::cout << "OK: error máximo DFT/IDFT=" << roundTripError << '\n';
        std::cout << "OK: RMSE contaminada/notch/gaussiano=" << noisyError << '/' << notchError
                  << '/' << gaussianError << '\n';
        std::cout << "OK: atenuación relativa del pico notch=" << attenuation << '\n';
        std::cout << "OK: sobreoscilación ideal/gaussiana=" << idealOvershoot << '/'
                  << gaussianOvershoot << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
