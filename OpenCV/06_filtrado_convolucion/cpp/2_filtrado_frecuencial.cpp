#include <opencv2/opencv.hpp>

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kSigma = 2.2;
constexpr double kCutoff = 0.11;

struct Masks {
    cv::Mat idealLow;
    cv::Mat gaussianLow;
    cv::Mat gaussianHigh;
    cv::Mat bandReject;
};

cv::Mat makeScene(int height = 256, int width = 320) {
    cv::Mat image(height, width, CV_8UC1);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const double value = 78.0 + 0.13 * x + 0.08 * y + 7.0 * std::sin(x / 47.0);
            image.at<uchar>(y, x) = cv::saturate_cast<uchar>(value);
        }
    }
    cv::rectangle(image, {28, 26}, {134, 116}, cv::Scalar(190), 3);
    cv::rectangle(image, {50, 49}, {108, 91}, cv::Scalar(54), cv::FILLED);
    cv::circle(image, {235, 72}, 38, cv::Scalar(218), 3);
    cv::line(image, {183, 119}, {286, 119}, cv::Scalar(38), 5);
    cv::rectangle(image, {30, 149}, {150, 226}, cv::Scalar(61), cv::FILLED);
    for (int x = 38; x < 146; x += 8) {
        cv::rectangle(image, {x, 158}, {x + 3, 216}, cv::Scalar(218), cv::FILLED);
    }
    cv::rectangle(image, {190, 151}, {288, 224}, cv::Scalar(204), cv::FILLED);
    cv::rectangle(image, {190, 151}, {226, 224}, cv::Scalar(48), cv::FILLED);
    return image;
}

double signedFrequency(int index, int length) {
    return index <= length / 2 ? static_cast<double>(index) / length
                               : static_cast<double>(index - length) / length;
}

Masks makeMasks(cv::Size size) {
    Masks masks{
        cv::Mat(size, CV_32FC1),
        cv::Mat(size, CV_32FC1),
        cv::Mat(size, CV_32FC1),
        cv::Mat(size, CV_32FC1),
    };
    for (int y = 0; y < size.height; ++y) {
        const double fy = signedFrequency(y, size.height);
        for (int x = 0; x < size.width; ++x) {
            const double fx = signedFrequency(x, size.width);
            const double radius = std::sqrt(fx * fx + fy * fy);
            const float ideal = radius <= kCutoff ? 1.0F : 0.0F;
            const float gaussian = static_cast<float>(std::exp(-2.0 * kPi * kPi * kSigma * kSigma * radius * radius));
            masks.idealLow.at<float>(y, x) = ideal;
            masks.gaussianLow.at<float>(y, x) = gaussian;
            masks.gaussianHigh.at<float>(y, x) = 1.0F - gaussian;
            masks.bandReject.at<float>(y, x) = (radius < 0.115 || radius > 0.155) ? 1.0F : 0.0F;
        }
    }
    return masks;
}

cv::Mat dftFilter(const cv::Mat& image, const cv::Mat& mask) {
    cv::Mat floatImage, spectrum;
    image.convertTo(floatImage, CV_32F);
    cv::dft(floatImage, spectrum, cv::DFT_COMPLEX_OUTPUT);
    std::vector<cv::Mat> planes;
    cv::split(spectrum, planes);
    planes[0] = planes[0].mul(mask);
    planes[1] = planes[1].mul(mask);
    cv::merge(planes, spectrum);
    cv::Mat result;
    cv::idft(spectrum, result, cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);
    return result;
}

cv::Mat gaussianDft(const cv::Mat& image) {
    return dftFilter(image, makeMasks(image.size()).gaussianLow);
}

cv::Mat gaussianDftReflectPadded(const cv::Mat& image, int padding = 64) {
    cv::Mat padded, filtered;
    cv::copyMakeBorder(image, padded, padding, padding, padding, padding, cv::BORDER_REFLECT_101);
    filtered = gaussianDft(padded);
    return filtered(cv::Rect(padding, padding, image.cols, image.rows)).clone();
}

double rmse(const cv::Mat& first, const cv::Mat& second, int margin = 0) {
    cv::Rect region(0, 0, first.cols, first.rows);
    if (margin > 0) region = cv::Rect(margin, margin, first.cols - 2 * margin, first.rows - 2 * margin);
    cv::Mat firstFloat, secondFloat, difference;
    first(region).convertTo(firstFloat, CV_32F);
    second(region).convertTo(secondFloat, CV_32F);
    cv::absdiff(firstFloat, secondFloat, difference);
    return cv::norm(difference, cv::NORM_L2) / std::sqrt(static_cast<double>(difference.total()));
}

double meanRightEdge(const cv::Mat& image, int width = 8) {
    return cv::mean(image(cv::Rect(image.cols - width, 0, width, image.rows)))[0];
}

}  // namespace

int main() {
    const cv::Mat clean = makeScene();
    const Masks masks = makeMasks(clean.size());
    const cv::Mat gaussianFrequency = dftFilter(clean, masks.gaussianLow);
    const cv::Mat gaussianSpatial = [&] {
        cv::Mat result;
        cv::GaussianBlur(clean, result, {0, 0}, kSigma, 0, cv::BORDER_REFLECT_101);
        return result;
    }();
    const double gaussianInteriorRmse = rmse(gaussianFrequency, gaussianSpatial, 12);
    CV_Assert(gaussianInteriorRmse < 1.5);

    cv::Mat edge(256, 256, CV_8UC1, cv::Scalar(52));
    edge.colRange(edge.cols / 2, edge.cols).setTo(190);
    const cv::Mat idealEdge = dftFilter(edge, makeMasks(edge.size()).idealLow);
    const cv::Mat gaussianEdge = gaussianDft(edge);
    cv::Mat spatialEdge;
    cv::GaussianBlur(edge, spatialEdge, {0, 0}, kSigma, 0, cv::BORDER_REFLECT_101);
    const int center = edge.cols / 2;
    const cv::Mat idealProfile = idealEdge.row(edge.rows / 2);
    double localMinimum = 255.0;
    double localMaximum = 0.0;
    for (int x = center - 40; x < center; ++x) localMinimum = std::min(localMinimum, static_cast<double>(idealProfile.at<float>(0, x)));
    for (int x = center; x < center + 40; ++x) localMaximum = std::max(localMaximum, static_cast<double>(idealProfile.at<float>(0, x)));
    const double ringing = std::max({52.0 - localMinimum, localMaximum - 190.0, 0.0});
    CV_Assert(ringing > 1.0);

    cv::Mat boundary(192, 256, CV_8UC1, cv::Scalar(34));
    cv::rectangle(boundary, {0, 58}, {19, 132}, cv::Scalar(218), cv::FILLED);
    const cv::Mat unpadded = gaussianDft(boundary);
    const cv::Mat padded = gaussianDftReflectPadded(boundary);
    cv::Mat spatialBoundary;
    cv::GaussianBlur(boundary, spatialBoundary, {0, 0}, kSigma, 0, cv::BORDER_REFLECT_101);
    const double wrapDifference = meanRightEdge(unpadded) - meanRightEdge(padded);
    const double paddedRmse = rmse(padded, spatialBoundary, 10);
    CV_Assert(wrapDifference > 0.05);
    CV_Assert(paddedRmse < 1.5);

    std::cout << "OK: RMSE interior DFT gaussiano vs. espacial=" << gaussianInteriorRmse << "\n";
    std::cout << "OK: sobreoscilación del paso bajo ideal=" << ringing << " niveles\n";
    std::cout << "OK: media borde opuesto sin/con padding=" << meanRightEdge(unpadded) << "/" << meanRightEdge(padded)
              << " (diferencia " << wrapDifference << ")\n";
    std::cout << "OK: RMSE interior con padding reflejado vs. gaussiano espacial=" << paddedRmse << "\n";
    return 0;
}
