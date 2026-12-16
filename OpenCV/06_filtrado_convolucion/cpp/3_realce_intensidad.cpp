#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

const cv::Rect kFlatRoi(260, 28, 46, 44);
const cv::Rect kColorRoi(32, 90, 64, 55);

cv::Mat makeScene() {
    constexpr int height = 240;
    constexpr int width = 320;
    cv::Mat base(height, width, CV_32FC3, cv::Scalar(105, 112, 121));
    cv::rectangle(base, {24, 28}, {112, 82}, cv::Scalar(176, 184, 194), -1);
    cv::rectangle(base, {32, 35}, {70, 75}, cv::Scalar(42, 48, 56), -1);
    cv::circle(base, {211, 64}, 30, cv::Scalar(42, 58, 210), -1);
    cv::rectangle(base, {26, 105}, {154, 211}, cv::Scalar(63, 72, 81), -1);
    for (int x = 34; x < 151; x += 10) {
        cv::line(base, {x, 115}, {x, 198}, cv::Scalar(210, 218, 227), 3);
    }
    cv::rectangle(base, {177, 115}, {291, 207}, cv::Scalar(187, 193, 201), -1);
    cv::rectangle(base, {190, 128}, {236, 195}, cv::Scalar(58, 64, 73), -1);
    cv::putText(base, "CV", {245, 177}, cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(47, 54, 68), 2, cv::LINE_AA);

    cv::Mat image(height, width, CV_8UC3);
    cv::RNG rng(3303);
    for (int y = 0; y < height; ++y) {
        const float vertical = 0.91F + 0.09F * std::cos((static_cast<float>(y) / height) * CV_PI);
        for (int x = 0; x < width; ++x) {
            const float illumination = (0.42F + 0.48F * (static_cast<float>(x) / (width - 1))) * vertical;
            cv::Vec3f source = base.at<cv::Vec3f>(y, x);
            cv::Vec3b pixel;
            for (int channel = 0; channel < 3; ++channel) {
                const float value = (x >= 258 && x < 309 ? 92.0F : source[channel]) * illumination + rng.gaussian(5.0);
                pixel[channel] = cv::saturate_cast<uchar>(value);
            }
            image.at<cv::Vec3b>(y, x) = pixel;
        }
    }
    return image;
}

cv::Mat lightness_lstar(const cv::Mat& image) {
    cv::Mat lab;
    cv::cvtColor(image, lab, cv::COLOR_BGR2Lab);
    std::vector<cv::Mat> channels;
    cv::split(lab, channels);
    return channels[0];
}

cv::Mat replaceLuminance(const cv::Mat& image, const cv::Mat& newL) {
    cv::Mat lab;
    cv::cvtColor(image, lab, cv::COLOR_BGR2Lab);
    std::vector<cv::Mat> channels;
    cv::split(lab, channels);
    channels[0] = newL;
    cv::merge(channels, lab);
    cv::Mat result;
    cv::cvtColor(lab, result, cv::COLOR_Lab2BGR);
    return result;
}

cv::Mat percentileStretch(const cv::Mat& channel) {
    cv::Mat sorted;
    cv::sort(channel.reshape(1, 1), sorted, cv::SORT_ASCENDING);
    const int count = static_cast<int>(sorted.total());
    const float low = sorted.at<uchar>(0, static_cast<int>(0.02 * (count - 1)));
    const float high = sorted.at<uchar>(0, static_cast<int>(0.98 * (count - 1)));
    if (high <= low) return channel.clone();
    cv::Mat result(channel.size(), CV_8U);
    for (int y = 0; y < channel.rows; ++y) {
        for (int x = 0; x < channel.cols; ++x) {
            const float value = channel.at<uchar>(y, x);
            result.at<uchar>(y, x) = cv::saturate_cast<uchar>((value - low) * 255.0F / (high - low));
        }
    }
    return result;
}

cv::Mat gammaTransform(const cv::Mat& channel) {
    cv::Mat result(channel.size(), CV_8U);
    for (int y = 0; y < channel.rows; ++y) {
        for (int x = 0; x < channel.cols; ++x) {
            const float normalized = channel.at<uchar>(y, x) / 255.0F;
            result.at<uchar>(y, x) = cv::saturate_cast<uchar>(255.0F * std::pow(normalized, 0.68F));
        }
    }
    return result;
}

double percentile(const cv::Mat& channel, double fraction) {
    cv::Mat sorted;
    cv::sort(channel.reshape(1, 1), sorted, cv::SORT_ASCENDING);
    const int index = static_cast<int>(fraction * (sorted.total() - 1));
    return sorted.at<uchar>(0, index);
}

struct Metrics {
    double range;
    double flatStd;
    double saturation;
};

Metrics measure(const cv::Mat& image) {
    cv::Mat l = lightness_lstar(image);
    const double low = percentile(l, 0.02);
    const double high = percentile(l, 0.98);
    const cv::Mat roi = l(kFlatRoi);
    cv::Scalar mean, stddev;
    cv::meanStdDev(roi, mean, stddev);
    const int saturated = cv::countNonZero((l <= 2) | (l >= 253));
    const double saturation = 100.0 * saturated / static_cast<double>(l.total());
    return {high - low, stddev[0], saturation};
}

double hueShiftDegrees(const cv::Mat& original, const cv::Mat& transformed) {
    cv::Mat hsvOriginal, hsvTransformed;
    cv::cvtColor(original, hsvOriginal, cv::COLOR_BGR2HSV);
    cv::cvtColor(transformed, hsvTransformed, cv::COLOR_BGR2HSV);
    double sum = 0.0;
    int count = 0;
    for (int y = kColorRoi.y; y < kColorRoi.y + kColorRoi.height; ++y) {
        for (int x = kColorRoi.x; x < kColorRoi.x + kColorRoi.width; ++x) {
            if (hsvOriginal.at<cv::Vec3b>(y, x)[1] <= 45) continue;
            int delta = 2 * (static_cast<int>(hsvTransformed.at<cv::Vec3b>(y, x)[0]) -
                             static_cast<int>(hsvOriginal.at<cv::Vec3b>(y, x)[0]));
            if (delta > 180) delta -= 360;
            if (delta < -180) delta += 360;
            sum += std::abs(delta);
            ++count;
        }
    }
    return count == 0 ? 0.0 : sum / count;
}

}  // namespace

int main() {
    const cv::Mat input = makeScene();
    const cv::Mat inputL = lightness_lstar(input);
    cv::Mat globalEqualized, claheL;
    cv::equalizeHist(inputL, globalEqualized);
    cv::createCLAHE(2.0, cv::Size(8, 8))->apply(inputL, claheL);
    std::vector<cv::Mat> channels;
    cv::split(input, channels);
    for (cv::Mat& channel : channels) cv::equalizeHist(channel, channel);

    std::map<std::string, cv::Mat> results{
        {"Original", input},
        {"Estiramiento lineal P2-P98", replaceLuminance(input, percentileStretch(inputL))},
        {"Gamma (0.68)", replaceLuminance(input, gammaTransform(inputL))},
        {"Igualacion global", replaceLuminance(input, globalEqualized)},
        {"CLAHE en L* (Lab)", replaceLuminance(input, claheL)},
        {"Igualacion por canal BGR", cv::Mat()},
    };
    cv::merge(channels, results["Igualacion por canal BGR"]);

    std::cout << std::left << std::setw(34) << "Metodo" << std::right << std::setw(13) << "Rango P2-P98"
              << std::setw(17) << "Desv. ROI plana" << std::setw(15) << "Saturacion %\n";
    for (const auto& [name, image] : results) {
        const Metrics m = measure(image);
        std::cout << std::left << std::setw(34) << name << std::right << std::setw(13) << std::fixed
                  << std::setprecision(1) << m.range << std::setw(17) << std::setprecision(2) << m.flatStd
                  << std::setw(15) << m.saturation << '\n';
    }

    const double originalNoise = measure(results.at("Original")).flatStd;
    const double claheNoise = measure(results.at("CLAHE en L* (Lab)")).flatStd;
    const double bgrHueShift = hueShiftDegrees(input, results.at("Igualacion por canal BGR"));
    const double claheHueShift = hueShiftDegrees(input, results.at("CLAHE en L* (Lab)"));
    std::cout << "Cambio medio de matiz ROI roja: BGR=" << bgrHueShift << " grados; CLAHE en L*="
              << claheHueShift << " grados\n";
    if (!(claheNoise > originalNoise && bgrHueShift > claheHueShift)) {
        std::cerr << "La escena no mostro los efectos secundarios esperados.\n";
        return 2;
    }
    std::cout << "Comparacion completada; las figuras pedagogicas se generan con el programa Python.\n";
    return 0;
}
