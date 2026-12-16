#include <opencv2/opencv.hpp>

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Scene {
    cv::Mat clean;
    cv::Mat noisy;
    cv::Mat shapeMask;
};

struct EdgeMetrics {
    double precision;
    double recall;
    double f1;
    double noiseEdgePercent;
};

const cv::Rect kNoiseRoi(270, 25, 45, 83);
constexpr std::array<double, 3> kSigmas{0.0, 0.8, 1.6};
constexpr std::array<std::array<int, 2>, 3> kThresholds{{{30, 90}, {60, 180}, {100, 200}}};

Scene makeScene(int height = 240, int width = 320, double noiseSigma = 18.0) {
    Scene scene;
    scene.clean = cv::Mat(height, width, CV_8U, cv::Scalar(42));
    scene.shapeMask = cv::Mat::zeros(height, width, CV_8U);

    cv::rectangle(scene.clean, {30, 25}, {118, 104}, cv::Scalar(190), -1);
    cv::rectangle(scene.shapeMask, {30, 25}, {118, 104}, cv::Scalar(255), -1);
    cv::circle(scene.clean, {211, 69}, 33, cv::Scalar(158), -1);
    cv::circle(scene.shapeMask, {211, 69}, 33, cv::Scalar(255), -1);

    const std::vector<cv::Point> polygon{{37, 145}, {143, 169}, {115, 215}, {43, 194}};
    cv::fillPoly(scene.clean, std::vector<std::vector<cv::Point>>{polygon}, cv::Scalar(220));
    cv::fillPoly(scene.shapeMask, std::vector<std::vector<cv::Point>>{polygon}, cv::Scalar(255));

    cv::rectangle(scene.clean, {177, 142}, {249, 205}, cv::Scalar(91), -1);
    cv::rectangle(scene.shapeMask, {177, 142}, {249, 205}, cv::Scalar(255), -1);
    for (int x = 183; x < 246; x += 9) {
        cv::line(scene.clean, {x, 151}, {x, 195}, cv::Scalar(218), 2);
        cv::line(scene.shapeMask, {x, 151}, {x, 195}, cv::Scalar(255), 2);
    }

    scene.noisy = cv::Mat(height, width, CV_8U);
    cv::RNG rng(3404);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const double value = scene.clean.at<uchar>(y, x) + rng.gaussian(noiseSigma);
            scene.noisy.at<uchar>(y, x) = cv::saturate_cast<uchar>(value);
        }
    }
    return scene;
}

cv::Mat cannyEdges(const cv::Mat& image, double sigma, int low, int high) {
    cv::Mat source = image;
    if (sigma > 0.0) {
        int kernel = static_cast<int>(std::ceil(6.0 * sigma)) | 1;
        cv::GaussianBlur(image, source, cv::Size(kernel, kernel), sigma, sigma);
    }
    cv::Mat edges;
    cv::Canny(source, edges, low, high, 3, true);
    return edges;
}

EdgeMetrics measureEdges(const cv::Mat& predicted, const cv::Mat& reference) {
    cv::Mat toReference, toPredicted;
    cv::distanceTransform(255 - reference, toReference, cv::DIST_L2, 3);
    cv::distanceTransform(255 - predicted, toPredicted, cv::DIST_L2, 3);

    const int predictedCount = cv::countNonZero(predicted);
    const int referenceCount = cv::countNonZero(reference);
    double precision = 0.0;
    double recall = 0.0;
    if (predictedCount > 0 && referenceCount > 0) {
        cv::Mat closeToReference, closeToPredicted, predictedMask, referenceMask;
        cv::compare(toReference, 2.0, closeToReference, cv::CMP_LE);
        cv::compare(toPredicted, 2.0, closeToPredicted, cv::CMP_LE);
        cv::compare(predicted, 0, predictedMask, cv::CMP_GT);
        cv::compare(reference, 0, referenceMask, cv::CMP_GT);
        precision = static_cast<double>(cv::countNonZero(closeToReference & predictedMask)) / predictedCount;
        recall = static_cast<double>(cv::countNonZero(closeToPredicted & referenceMask)) / referenceCount;
    }
    const double f1 = (precision + recall) == 0.0 ? 0.0 : 2.0 * precision * recall / (precision + recall);
    const double noiseEdgePercent = 100.0 * cv::countNonZero(predicted(kNoiseRoi)) / kNoiseRoi.area();
    return {precision, recall, f1, noiseEdgePercent};
}

}  // namespace

int main(int argc, char** argv) {
    double noiseSigma = 18.0;
    if (argc > 1) noiseSigma = std::stod(argv[1]);
    if (noiseSigma < 0.0) throw std::invalid_argument("La desviacion del ruido no puede ser negativa");

    const Scene scene = makeScene(240, 320, noiseSigma);
    cv::Mat reference;
    cv::Canny(scene.shapeMask, reference, 50, 150);

    cv::Mat gx, gy, laplacian, smoothed, laplacianSmoothed;
    cv::Sobel(scene.noisy, gx, CV_32F, 1, 0, 3);
    cv::Sobel(scene.noisy, gy, CV_32F, 0, 1, 3);
    cv::Laplacian(scene.noisy, laplacian, CV_32F, 3);
    cv::GaussianBlur(scene.noisy, smoothed, cv::Size(5, 5), 0.8, 0.8);
    cv::Laplacian(smoothed, laplacianSmoothed, CV_32F, 3);
    double gxMin, gxMax, gyMin, gyMax, lapMin, lapMax, lapSmoothMin, lapSmoothMax;
    cv::minMaxLoc(gx, &gxMin, &gxMax);
    cv::minMaxLoc(gy, &gyMin, &gyMax);
    cv::minMaxLoc(laplacian, &lapMin, &lapMax);
    cv::minMaxLoc(laplacianSmoothed, &lapSmoothMin, &lapSmoothMax);
    if (!(gxMin < 0.0 && gxMax > 0.0 && gyMin < 0.0 && gyMax > 0.0 && lapMin < 0.0 && lapMax > 0.0)) {
        std::cerr << "Las respuestas firmadas no contienen ambos signos.\n";
        return 2;
    }

    std::cout << "Rango firmado Sobel Ix: [" << gxMin << ", " << gxMax << "]\n";
    std::cout << "Rango firmado Sobel Iy: [" << gyMin << ", " << gyMax << "]\n";
    std::cout << "Rango firmado Laplaciana: [" << lapMin << ", " << lapMax << "]\n";
    std::cout << "Rango Laplaciana tras suavizado gaussiano: [" << lapSmoothMin << ", " << lapSmoothMax << "]\n";
    std::cout << "sigma  umbrales  precision  recall  F1 (tol. 2 px)  bordes en parche plano %\n";
    for (double sigma : kSigmas) {
        for (const auto& pair : kThresholds) {
            const cv::Mat edges = cannyEdges(scene.noisy, sigma, pair[0], pair[1]);
            const EdgeMetrics m = measureEdges(edges, reference);
            std::cout << std::fixed << std::setprecision(1) << std::setw(4) << sigma << "   " << std::setw(3)
                      << pair[0] << '/' << std::left << std::setw(4) << pair[1] << std::right << std::setprecision(2)
                      << "      " << std::setw(5) << m.precision << "     " << std::setw(5) << m.recall << "       "
                      << std::setw(5) << m.f1 << "                  " << std::setw(6) << m.noiseEdgePercent << '\n';
        }
    }
    std::cout << "Tolerancia de precision/recall: 2 px; parche plano y bordes de referencia son sinteticos.\n";
    return 0;
}
