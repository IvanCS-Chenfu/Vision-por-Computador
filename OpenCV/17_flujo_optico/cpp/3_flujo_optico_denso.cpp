#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <numeric>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
constexpr int kWidth = 640;
constexpr int kHeight = 360;
const std::vector<int> kWindows{9, 21, 35};

struct Scenario {
    std::string name;
    cv::Mat first;
    cv::Mat second;
    cv::Mat groundTruth;
    cv::Mat valid;
};

cv::Mat texturedScene(int seed) {
    cv::Mat image(kHeight, kWidth, CV_8UC1);
    cv::RNG rng(seed);
    rng.fill(image, cv::RNG::UNIFORM, 35, 220);
    cv::GaussianBlur(image, image, {3, 3}, .6);
    for (int row = 0; row < 6; ++row) {
        for (int col = 0; col < 10; ++col) {
            const int x = 28 + col * 62;
            const int y = 25 + row * 57;
            const int code = (row * 5 + col * 7 + seed) % 8;
            cv::rectangle(image, {x, y}, {x + 45, y + 38}, cv::Scalar(20 + code * 28), 2);
            cv::circle(image, {x + 13, y + 12}, 4 + code % 4,
                       cv::Scalar(code % 2 ? 245 : 12), -1);
            cv::line(image, {x + 4, y + 34}, {x + 39, y + 6},
                     cv::Scalar(code % 2 ? 10 : 248), 2);
        }
    }
    return image;
}

std::vector<Scenario> makeScenarios() {
    std::vector<Scenario> scenarios;
    {
        const float dx = 8.0F, dy = 5.0F;
        cv::Mat first = texturedScene(17), second;
        cv::warpAffine(first, second, cv::Matx23f(1, 0, dx, 0, 1, dy), first.size(),
                       cv::INTER_LINEAR, cv::BORDER_REFLECT);
        cv::Mat truth(kHeight, kWidth, CV_32FC2, cv::Scalar(dx, dy));
        cv::Mat valid(kHeight, kWidth, CV_8UC1, cv::Scalar(0));
        for (int y = 0; y + dy < kHeight; ++y)
            for (int x = 0; x + dx < kWidth; ++x)
                valid.at<unsigned char>(y, x) = 255;
        scenarios.push_back({"traslacion", first, second, truth, valid});
    }
    {
        const int x0 = 175, y0 = 92, objectWidth = 190, objectHeight = 160;
        const int dx = 26, dy = 12;
        cv::Mat background = texturedScene(29), objectTexture = texturedScene(47);
        cv::Mat first = background.clone(), second = background.clone();
        const cv::Mat patch = objectTexture(cv::Rect(90, 35, objectWidth, objectHeight));
        patch.copyTo(first(cv::Rect(x0, y0, objectWidth, objectHeight)));
        patch.copyTo(second(cv::Rect(x0 + dx, y0 + dy, objectWidth, objectHeight)));
        cv::Mat oldMask(kHeight, kWidth, CV_8UC1, cv::Scalar(0));
        cv::Mat newMask(kHeight, kWidth, CV_8UC1, cv::Scalar(0));
        cv::rectangle(oldMask, {x0, y0, objectWidth, objectHeight}, cv::Scalar(255), -1);
        cv::rectangle(newMask, {x0 + dx, y0 + dy, objectWidth, objectHeight}, cv::Scalar(255), -1);
        cv::Mat truth(kHeight, kWidth, CV_32FC2, cv::Scalar(0, 0));
        cv::Mat valid(kHeight, kWidth, CV_8UC1, cv::Scalar(0));
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                const bool sourceObject = oldMask.at<unsigned char>(y, x) != 0;
                if (!sourceObject && newMask.at<unsigned char>(y, x) == 0) {
                    valid.at<unsigned char>(y, x) = 255;
                } else if (sourceObject && newMask.at<unsigned char>(y + dy, x + dx) != 0) {
                    valid.at<unsigned char>(y, x) = 255;
                    truth.at<cv::Vec2f>(y, x) = cv::Vec2f(static_cast<float>(dx), static_cast<float>(dy));
                }
            }
        }
        scenarios.push_back({"capas_y_occlusion", first, second, truth, valid});
    }
    return scenarios;
}

std::vector<float> denseErrors(const cv::Mat& flow, const Scenario& scene) {
    std::vector<float> errors;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            if (!scene.valid.at<unsigned char>(y, x)) continue;
            const cv::Vec2f difference = flow.at<cv::Vec2f>(y, x) -
                                         scene.groundTruth.at<cv::Vec2f>(y, x);
            errors.push_back(std::sqrt(difference.dot(difference)));
        }
    }
    return errors;
}

std::vector<float> sparseErrors(const Scenario& scene) {
    std::vector<cv::Point2f> firstPoints, secondPoints;
    cv::goodFeaturesToTrack(scene.first, firstPoints, 180, .01, 12, cv::noArray(), 7, false);
    std::vector<unsigned char> status;
    std::vector<float> error;
    const cv::TermCriteria criteria(cv::TermCriteria::EPS | cv::TermCriteria::COUNT, 30, .01);
    cv::calcOpticalFlowPyrLK(scene.first, scene.second, firstPoints, secondPoints,
                             status, error, {21, 21}, 3, criteria);
    std::vector<float> errors;
    for (std::size_t i = 0; i < firstPoints.size(); ++i) {
        if (!status[i]) continue;
        const auto p0 = firstPoints[i];
        const auto p1 = secondPoints[i];
        if (p1.x < 0 || p1.x >= kWidth || p1.y < 0 || p1.y >= kHeight) continue;
        const int x = std::clamp(cvRound(p0.x), 0, kWidth - 1);
        const int y = std::clamp(cvRound(p0.y), 0, kHeight - 1);
        if (!scene.valid.at<unsigned char>(y, x)) continue;
        const cv::Point2f gt(scene.groundTruth.at<cv::Vec2f>(y, x));
        errors.push_back(static_cast<float>(cv::norm((p1 - p0) - gt)));
    }
    return errors;
}

float percentile(std::vector<float> values, double fraction) {
    std::sort(values.begin(), values.end());
    const auto index = static_cast<std::size_t>(fraction * (values.size() - 1));
    return values[index];
}

void writeRow(std::ofstream& out, const std::string& scenario, const std::string& method,
              const std::string& window, const std::vector<float>& errors,
              double evaluatedImagePercent) {
    const double mean = std::accumulate(errors.begin(), errors.end(), 0.0) / errors.size();
    out << scenario << ',' << method << ',' << window << ',' << errors.size() << ','
        << std::fixed << std::setprecision(2) << evaluatedImagePercent << ','
        << std::setprecision(4) << mean << ',' << percentile(errors, .5) << ','
        << percentile(errors, .9) << '\n';
}

void writeMetrics(const fs::path& output, const std::vector<Scenario>& scenarios) {
    std::ofstream csv(output / "3_metricas_flujo_denso.csv");
    csv.imbue(std::locale::classic());
    csv << "escenario,metodo,ventana_px,muestras_validas,muestras_evaluables_pct_imagen,error_endpoint_medio_px,error_endpoint_mediano_px,error_endpoint_p90_px\n";
    for (const auto& scene : scenarios) {
        for (int window : kWindows) {
            cv::Mat flow;
            cv::calcOpticalFlowFarneback(scene.first, scene.second, flow, .5, 3,
                                         window, 3, 5, 1.2, 0);
            const auto errors = denseErrors(flow, scene);
            const double coverage = 100.0 * cv::countNonZero(scene.valid) / (kWidth * kHeight);
            writeRow(csv, scene.name, "Farneback_denso", std::to_string(window), errors, coverage);
        }
        const auto errors = sparseErrors(scene);
        const double coverage = 100.0 * errors.size() / (kWidth * kHeight);
        writeRow(csv, scene.name, "LucasKanade_dispersa", "21", errors, coverage);
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const fs::path output = argc > 1 ? argv[1] : fs::current_path();
        fs::create_directories(output);
        const auto scenarios = makeScenarios();
        writeMetrics(output, scenarios);
        std::cout << "Escenarios: " << scenarios.size() << " | ventanas Farneback: 9, 21, 35 px"
                  << " | metricas guardadas en " << (output / "3_metricas_flujo_denso.csv") << '\n';
    } catch (const std::exception& exception) {
        std::cerr << "Error: " << exception.what() << '\n';
        return 1;
    }
    return 0;
}
