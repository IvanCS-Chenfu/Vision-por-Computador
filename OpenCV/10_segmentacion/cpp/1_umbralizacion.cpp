#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

struct Scene {
    cv::Mat gray;
    cv::Mat gray_reference;
    cv::Mat color;
    cv::Mat color_reference;
};

struct Scores {
    double precision;
    double recall;
    double f1;
    double iou;
    double false_positive_percent;
};

Scene make_scenes(int height = 240, int width = 320) {
    Scene scene;
    scene.gray = cv::Mat(height, width, CV_8UC1);
    scene.gray_reference = cv::Mat::zeros(height, width, CV_8UC1);
    cv::rectangle(scene.gray_reference, cv::Point(70, 70), cv::Point(105, 170), cv::Scalar(255), cv::FILLED);
    cv::circle(scene.gray_reference, cv::Point(220, 120), 27, cv::Scalar(255), cv::FILLED);

    for (int y = 0; y < height; ++y) {
        const double texture = 2.0 * std::sin(8.0 * CV_PI * y / height);
        for (int x = 0; x < width; ++x) {
            const double gradient = 72.0 + (190.0 - 72.0) * x / (width - 1);
            const bool foreground = scene.gray_reference.at<unsigned char>(y, x) > 0;
            scene.gray.at<unsigned char>(y, x) = cv::saturate_cast<unsigned char>(std::lround(foreground ? 48.0 : gradient + texture));
        }
    }

    cv::Mat hsv(height, width, CV_8UC3);
    scene.color_reference = cv::Mat::zeros(height, width, CV_8UC1);
    cv::circle(scene.color_reference, cv::Point(118, 120), 62, cv::Scalar(255), cv::FILLED);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const auto v = cv::saturate_cast<unsigned char>(95.0 + (190.0 - 95.0) * x / (width - 1));
            hsv.at<cv::Vec3b>(y, x) = cv::Vec3b(92, 105, v);
            if (scene.color_reference.at<unsigned char>(y, x) > 0) {
                hsv.at<cv::Vec3b>(y, x) = cv::Vec3b(2, 220, 210);
            }
        }
    }
    cv::Mat shadow = cv::Mat::zeros(height, width, CV_8UC1);
    cv::ellipse(shadow, cv::Point(118, 91), cv::Size(55, 24), 0.0, 180.0, 360.0, cv::Scalar(255), cv::FILLED);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (shadow.at<unsigned char>(y, x) > 0 && scene.color_reference.at<unsigned char>(y, x) > 0) {
                hsv.at<cv::Vec3b>(y, x) = cv::Vec3b(2, 100, 105);
            }
        }
    }
    cv::rectangle(hsv, cv::Point(226, 72), cv::Point(287, 167), cv::Scalar(2, 220, 210), cv::FILLED);
    cv::cvtColor(hsv, scene.color, cv::COLOR_HSV2BGR);
    return scene;
}

Scores score_mask(const cv::Mat& predicted, const cv::Mat& reference) {
    cv::Mat pred, truth, true_positive, false_positive, false_negative, outside;
    cv::compare(predicted, 0, pred, cv::CMP_GT);
    cv::compare(reference, 0, truth, cv::CMP_GT);
    cv::bitwise_and(pred, truth, true_positive);
    cv::bitwise_not(truth, outside);
    cv::bitwise_and(pred, outside, false_positive);
    cv::bitwise_not(pred, false_negative);
    cv::bitwise_and(false_negative, truth, false_negative);
    const double tp = cv::countNonZero(true_positive);
    const double fp = cv::countNonZero(false_positive);
    const double fn = cv::countNonZero(false_negative);
    const double precision = tp + fp > 0.0 ? tp / (tp + fp) : 0.0;
    const double recall = tp + fn > 0.0 ? tp / (tp + fn) : 0.0;
    const double f1 = precision + recall > 0.0 ? 2.0 * precision * recall / (precision + recall) : 0.0;
    const double iou = tp + fp + fn > 0.0 ? tp / (tp + fp + fn) : 0.0;
    const double false_positive_percent = 100.0 * fp / std::max(cv::countNonZero(outside), 1);
    return {precision, recall, f1, iou, false_positive_percent};
}

void print_score(const std::string& name, const Scores& score) {
    std::cout << std::left << std::setw(31) << name << std::right
              << std::fixed << std::setprecision(3)
              << std::setw(9) << score.precision << std::setw(8) << score.recall
              << std::setw(7) << score.f1 << std::setw(7) << score.iou
              << std::setw(7) << std::setprecision(2) << score.false_positive_percent << '\n';
}

int main() {
    const Scene scene = make_scenes();
    cv::Mat fixed, otsu, adaptive_mean, adaptive_gaussian;
    cv::threshold(scene.gray, fixed, 90.0, 255.0, cv::THRESH_BINARY_INV);
    const double otsu_value = cv::threshold(scene.gray, otsu, 0.0, 255.0, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    cv::adaptiveThreshold(scene.gray, adaptive_mean, 255.0, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY_INV, 61, 4.0);
    cv::adaptiveThreshold(scene.gray, adaptive_gaussian, 255.0, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY_INV, 61, 4.0);

    cv::Mat hsv, color_mask;
    cv::cvtColor(scene.color, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(0, 70, 50), cv::Scalar(10, 255, 255), color_mask);

    std::cout << "Metodo                         Precision Recall     F1    IoU   FP %\n";
    print_score("Global fijo T=90", score_mask(fixed, scene.gray_reference));
    print_score("Otsu T=" + std::to_string(static_cast<int>(otsu_value)), score_mask(otsu, scene.gray_reference));
    print_score("Adaptativo media 61x61 C=4", score_mask(adaptive_mean, scene.gray_reference));
    print_score("Adaptativo gauss. 61x61 C=4", score_mask(adaptive_gaussian, scene.gray_reference));
    print_score("HSV inRange objeto rojo", score_mask(color_mask, scene.color_reference));
    return 0;
}
