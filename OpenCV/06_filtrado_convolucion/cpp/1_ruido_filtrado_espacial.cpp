#include <opencv2/opencv.hpp>

#include <cmath>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

constexpr int kHeight = 256;
constexpr int kWidth = 320;
constexpr double kGaussianSigma = 18.0;
constexpr double kImpulseDensity = 0.035;
const cv::Rect kDetailRoi(30, 150, 120, 75);

cv::Mat makeScene() {
    cv::Mat scene(kHeight, kWidth, CV_8UC1);
    for (int y = 0; y < scene.rows; ++y) {
        for (int x = 0; x < scene.cols; ++x) {
            const double value = 78.0 + 0.13 * x + 0.08 * y + 7.0 * std::sin(x / 47.0);
            scene.at<uchar>(y, x) = cv::saturate_cast<uchar>(value);
        }
    }
    cv::rectangle(scene, {28, 26}, {134, 116}, cv::Scalar(190), 3);
    cv::rectangle(scene, {50, 49}, {108, 91}, cv::Scalar(54), cv::FILLED);
    cv::circle(scene, {235, 72}, 38, cv::Scalar(218), 3);
    cv::line(scene, {183, 119}, {286, 119}, cv::Scalar(38), 5);
    cv::rectangle(scene, {30, 149}, {150, 226}, cv::Scalar(61), cv::FILLED);
    for (int x = 38; x < 146; x += 8) {
        cv::rectangle(scene, {x, 158}, {x + 3, 216}, cv::Scalar(218), cv::FILLED);
    }
    cv::rectangle(scene, {190, 151}, {288, 224}, cv::Scalar(204), cv::FILLED);
    cv::rectangle(scene, {190, 151}, {226, 224}, cv::Scalar(48), cv::FILLED);
    cv::line(scene, {237, 167}, {276, 167}, cv::Scalar(93), 3);
    cv::line(scene, {237, 185}, {276, 185}, cv::Scalar(93), 3);
    cv::line(scene, {237, 203}, {276, 203}, cv::Scalar(93), 3);
    return scene;
}

cv::Mat addGaussian(const cv::Mat& clean, cv::RNG& rng) {
    cv::Mat sourceFloat, noise(clean.size(), CV_32FC1), noisyFloat, noisy;
    clean.convertTo(sourceFloat, CV_32F);
    rng.fill(noise, cv::RNG::NORMAL, cv::Scalar(0), cv::Scalar(kGaussianSigma));
    cv::add(sourceFloat, noise, noisyFloat);
    noisyFloat.convertTo(noisy, CV_8U);
    return noisy;
}

cv::Mat addImpulse(const cv::Mat& clean, cv::RNG& rng) {
    cv::Mat noisy = clean.clone();
    for (int y = 0; y < noisy.rows; ++y) {
        for (int x = 0; x < noisy.cols; ++x) {
            const double draw = rng.uniform(0.0, 1.0);
            if (draw < kImpulseDensity / 2.0) noisy.at<uchar>(y, x) = 0;
            else if (draw < kImpulseDensity) noisy.at<uchar>(y, x) = 255;
        }
    }
    return noisy;
}

double rmse(const cv::Mat& reference, const cv::Mat& result, const cv::Rect* roi = nullptr) {
    cv::Mat difference, floatDifference;
    if (roi != nullptr) {
        cv::absdiff(reference(*roi), result(*roi), difference);
    } else {
        cv::absdiff(reference, result, difference);
    }
    difference.convertTo(floatDifference, CV_32F);
    return cv::norm(floatDifference, cv::NORM_L2) / std::sqrt(static_cast<double>(floatDifference.total()));
}

std::map<std::string, cv::Mat> filterImages(const cv::Mat& source) {
    std::map<std::string, cv::Mat> results;
    cv::blur(source, results["Media 5x5"], {5, 5});
    cv::GaussianBlur(source, results["Gaussiano 5x5"], {5, 5}, 1.1);
    cv::medianBlur(source, results["Mediana 5x5"], 5);
    cv::bilateralFilter(source, results["Bilateral"], 7, 30, 7);
    return results;
}

void printMetrics(const std::string& label, const cv::Mat& clean, const cv::Mat& corrupted) {
    std::cout << label << "\n";
    std::cout << "  método             RMSE global    RMSE detalle\n";
    std::cout << "  " << "Entrada" << "              " << rmse(clean, corrupted) << "       "
              << rmse(clean, corrupted, &kDetailRoi) << "\n";
    for (const auto& [name, result] : filterImages(corrupted)) {
        std::cout << "  " << name << "            " << rmse(clean, result) << "       "
                  << rmse(clean, result, &kDetailRoi) << "\n";
    }
}

}  // namespace

int main() {
    const cv::Mat clean = makeScene();
    cv::RNG rng(3101);
    const cv::Mat gaussianNoisy = addGaussian(clean, rng);
    const cv::Mat impulseNoisy = addImpulse(clean, rng);

    cv::Mat accumulated = cv::Mat::zeros(clean.size(), CV_32FC1);
    cv::Mat firstCapture;
    for (int index = 0; index < 5; ++index) {
        const cv::Mat capture = addGaussian(clean, rng);
        if (index == 0) firstCapture = capture;
        cv::Mat captureFloat;
        capture.convertTo(captureFloat, CV_32F);
        accumulated += captureFloat;
    }
    cv::Mat averageCapture;
    cv::Mat averageFloat = accumulated / 5.0;
    averageFloat.convertTo(averageCapture, CV_8U);
    const double oneCaptureRmse = rmse(clean, firstCapture);
    const double averageRmse = rmse(clean, averageCapture);
    CV_Assert(averageRmse < oneCaptureRmse);

    const auto gaussianFilters = filterImages(gaussianNoisy);
    const auto impulseFilters = filterImages(impulseNoisy);
    const double gaussianInputRmse = rmse(clean, gaussianNoisy);
    const double gaussianBilateralRmse = rmse(clean, gaussianFilters.at("Bilateral"));
    const double impulseBoxRmse = rmse(clean, impulseFilters.at("Media 5x5"));
    const double impulseMedianRmse = rmse(clean, impulseFilters.at("Mediana 5x5"));
    CV_Assert(gaussianBilateralRmse < gaussianInputRmse);
    CV_Assert(impulseMedianRmse < impulseBoxRmse);

    std::cout << "OK: RMSE de una captura/promedio de cinco=" << oneCaptureRmse << "/" << averageRmse << "\n";
    printMetrics("Ruido gaussiano", clean, gaussianNoisy);
    printMetrics("Ruido impulsivo", clean, impulseNoisy);
    return 0;
}
