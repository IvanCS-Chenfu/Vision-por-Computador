#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

struct Scene {
    cv::Mat image;
    cv::Mat binary;
    cv::Mat reference;
    cv::Point left;
    cv::Point right;
};

struct Result {
    std::string name;
    cv::Mat labels;
    int regions;
    double mean_best_iou;
};

Scene make_scene(int height = 280, int width = 420) {
    const cv::Point left(164, 140), right(236, 140);
    cv::Mat first = cv::Mat::zeros(height, width, CV_8UC1);
    cv::Mat second = cv::Mat::zeros(height, width, CV_8UC1);
    cv::circle(first, left, 52, cv::Scalar(255), -1, cv::LINE_AA);
    cv::circle(second, right, 52, cv::Scalar(255), -1, cv::LINE_AA);
    cv::Mat reference = cv::Mat::zeros(height, width, CV_32SC1);
    cv::Mat gray(height, width, CV_32FC1);

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const bool in_left = first.at<unsigned char>(y, x) > 0;
            const bool in_right = second.at<unsigned char>(y, x) > 0;
            int label = 0;
            if (in_left && !in_right) label = 2;
            if (in_right && !in_left) label = 3;
            if (in_left && in_right) {
                const int dl = (x - left.x) * (x - left.x) + (y - left.y) * (y - left.y);
                const int dr = (x - right.x) * (x - right.x) + (y - right.y) * (y - right.y);
                label = dl <= dr ? 2 : 3;
            }
            reference.at<int>(y, x) = label;
            double value = 184.0 + 23.0 * y / (height - 1.0) + 1.5 * std::sin(8.0 * x / (width - 1.0));
            if (label == 2) value = 119.0;
            if (label == 3) value = 126.0;
            gray.at<float>(y, x) = static_cast<float>(value);
        }
    }
    cv::line(gray, cv::Point(200, 104), cv::Point(200, 176), cv::Scalar(130), 1, cv::LINE_AA);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            gray.at<float>(y, x) += static_cast<float>(0.32 * std::sin(0.17 * x + 0.13 * y) + 0.24 * std::cos(0.11 * x - 0.19 * y));
        }
    }
    cv::Mat gray8;
    gray.convertTo(gray8, CV_8UC1);
    cv::Mat binary;
    cv::threshold(gray8, binary, 160, 255, cv::THRESH_BINARY_INV);
    cv::Mat image;
    cv::cvtColor(gray8, image, cv::COLOR_GRAY2BGR);
    return {image, binary, reference, left, right};
}

double mean_best_iou(const cv::Mat& predicted, const cv::Mat& reference, int& region_count) {
    std::vector<int> pred_ids, ref_ids;
    for (int y = 0; y < predicted.rows; ++y) {
        const int* pred_row = predicted.ptr<int>(y);
        const int* ref_row = reference.ptr<int>(y);
        for (int x = 0; x < predicted.cols; ++x) {
            if (pred_row[x] > 1) pred_ids.push_back(pred_row[x]);
            if (ref_row[x] > 1) ref_ids.push_back(ref_row[x]);
        }
    }
    std::sort(pred_ids.begin(), pred_ids.end());
    pred_ids.erase(std::unique(pred_ids.begin(), pred_ids.end()), pred_ids.end());
    std::sort(ref_ids.begin(), ref_ids.end());
    ref_ids.erase(std::unique(ref_ids.begin(), ref_ids.end()), ref_ids.end());
    region_count = static_cast<int>(pred_ids.size());
    if (ref_ids.empty()) return 0.0;

    std::vector<std::vector<double>> ious(ref_ids.size(), std::vector<double>(pred_ids.size(), 0.0));
    for (size_t ri = 0; ri < ref_ids.size(); ++ri) {
        for (size_t pi = 0; pi < pred_ids.size(); ++pi) {
            int intersection = 0, union_count = 0;
            for (int y = 0; y < predicted.rows; ++y) {
                const int* pred_row = predicted.ptr<int>(y);
                const int* ref_row = reference.ptr<int>(y);
                for (int x = 0; x < predicted.cols; ++x) {
                    const bool p = pred_row[x] == pred_ids[pi];
                    const bool r = ref_row[x] == ref_ids[ri];
                    intersection += p && r;
                    union_count += p || r;
                }
            }
            ious[ri][pi] = union_count ? static_cast<double>(intersection) / union_count : 0.0;
        }
    }

    double best = 0.0;
    if (pred_ids.size() >= ref_ids.size()) {
        std::vector<bool> used(pred_ids.size(), false);
        std::function<void(size_t, double)> search = [&](size_t ri, double total) {
            if (ri == ref_ids.size()) { best = std::max(best, total); return; }
            for (size_t pi = 0; pi < pred_ids.size(); ++pi) {
                if (!used[pi]) { used[pi] = true; search(ri + 1, total + ious[ri][pi]); used[pi] = false; }
            }
        };
        search(0, 0.0);
    } else {
        std::vector<bool> used(ref_ids.size(), false);
        std::function<void(size_t, double)> search = [&](size_t pi, double total) {
            if (pi == pred_ids.size()) { best = std::max(best, total); return; }
            for (size_t ri = 0; ri < ref_ids.size(); ++ri) {
                if (!used[ri]) { used[ri] = true; search(pi + 1, total + ious[ri][pi]); used[ri] = false; }
            }
        };
        search(0, 0.0);
    }
    return best / ref_ids.size();
}

cv::Mat make_markers(const Scene& scene, const std::string& mode) {
    cv::Mat sure_background, markers = cv::Mat::zeros(scene.binary.size(), CV_32SC1);
    cv::dilate(scene.binary, sure_background, cv::Mat::ones(7, 7, CV_8UC1));
    markers.setTo(1, sure_background == 0);
    if (mode == "correcto") {
        cv::circle(markers, scene.left, 14, cv::Scalar(2), -1);
        cv::circle(markers, scene.right, 14, cv::Scalar(3), -1);
    } else if (mode == "fusionado") {
        cv::circle(markers, scene.left, 14, cv::Scalar(2), -1);
    } else if (mode == "sobresegmentado") {
        const std::vector<cv::Point> seeds = {
            {scene.left.x - 16, scene.left.y}, {scene.left.x + 16, scene.left.y},
            {scene.right.x - 16, scene.right.y}, {scene.right.x + 16, scene.right.y}
        };
        for (size_t i = 0; i < seeds.size(); ++i) cv::circle(markers, seeds[i], 8, cv::Scalar(static_cast<int>(i) + 2), -1);
    }
    return markers;
}

Result watershed_result(const Scene& scene, const std::string& mode, const std::string& title) {
    cv::Mat markers = make_markers(scene, mode);
    cv::watershed(scene.image, markers);
    int regions = 0;
    const double score = mean_best_iou(markers, scene.reference, regions);
    return {title, markers, regions, score};
}

int main() {
    const Scene scene = make_scene();
    cv::Mat connected;
    const int labels_count = cv::connectedComponents(scene.binary, connected, 8, CV_32S);
    cv::Mat connected_labels = connected + 1;
    int regions = 0;
    const double connected_iou = mean_best_iou(connected_labels, scene.reference, regions);
    std::vector<Result> results;
    results.push_back({"Umbral + componentes", connected_labels, labels_count - 1, connected_iou});
    results.push_back(watershed_result(scene, "correcto", "Watershed: 2 semillas"));
    results.push_back(watershed_result(scene, "fusionado", "Watershed: 1 semilla"));
    results.push_back(watershed_result(scene, "sobresegmentado", "Watershed: 4 semillas"));

    std::cout << "Metodo                            regiones   media IoU por objeto\n";
    for (const auto& result : results) {
        std::cout << std::left << std::setw(34) << result.name << std::right
                  << std::setw(5) << result.regions << "          "
                  << std::fixed << std::setprecision(3) << result.mean_best_iou << '\n';
    }
    return 0;
}
