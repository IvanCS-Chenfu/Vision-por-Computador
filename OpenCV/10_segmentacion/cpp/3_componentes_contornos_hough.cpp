#include <opencv2/opencv.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

cv::Mat make_region_mask() {
    cv::Mat mask = cv::Mat::zeros(300, 440, CV_8UC1);
    cv::rectangle(mask, {35, 45}, {145, 145}, cv::Scalar(255), -1);
    cv::circle(mask, {255, 95}, 58, cv::Scalar(255), -1);
    cv::circle(mask, {255, 95}, 25, cv::Scalar(0), -1);
    // Dos cuadrados que solo se tocan en diagonal: uno bajo conectividad 8.
    cv::rectangle(mask, {65, 205}, {104, 244}, cv::Scalar(255), -1);
    cv::rectangle(mask, {104, 244}, {143, 283}, cv::Scalar(255), -1);
    return mask;
}

cv::Mat make_hough_image() {
    cv::Mat image(300, 440, CV_8UC1, cv::Scalar(238));
    cv::line(image, {35, 75}, {205, 75}, cv::Scalar(25), 3);
    cv::line(image, {35, 75}, {104, 75}, cv::Scalar(238), 3);
    cv::line(image, {118, 75}, {205, 75}, cv::Scalar(25), 3);
    cv::line(image, {55, 215}, {195, 115}, cv::Scalar(25), 3);
    cv::line(image, {258, 52}, {258, 105}, cv::Scalar(25), 3);
    cv::line(image, {258, 115}, {258, 184}, cv::Scalar(25), 3);
    cv::circle(image, {345, 90}, 40, cv::Scalar(25), 3, cv::LINE_AA);
    cv::circle(image, {345, 215}, 28, cv::Scalar(25), 3, cv::LINE_AA);
    for (int y = 0; y < image.rows; ++y) {
        for (int x = 0; x < image.cols; ++x) {
            const double texture = 1.2 * std::sin(x * 0.13 + y * 0.07);
            image.at<unsigned char>(y, x) = cv::saturate_cast<unsigned char>(image.at<unsigned char>(y, x) + texture);
        }
    }
    return image;
}

cv::Mat tile(const std::string& title, const cv::Mat& input, int width = 430, int height = 335) {
    cv::Mat image;
    if (input.channels() == 1) cv::cvtColor(input, image, cv::COLOR_GRAY2BGR);
    else image = input.clone();
    const double scale = std::min((width - 20.0) / image.cols, (height - 58.0) / image.rows);
    cv::resize(image, image, {static_cast<int>(std::round(image.cols * scale)), static_cast<int>(std::round(image.rows * scale))}, 0, 0, cv::INTER_NEAREST);
    cv::Mat canvas(height, width, CV_8UC3, cv::Scalar(45, 36, 29));
    cv::putText(canvas, title, {12, 27}, cv::FONT_HERSHEY_SIMPLEX, 0.58, cv::Scalar(247, 244, 240), 1, cv::LINE_AA);
    const int x = (width - image.cols) / 2;
    const int y = 44 + (height - 48 - image.rows) / 2;
    image.copyTo(canvas(cv::Rect(x, y, image.cols, image.rows)));
    return canvas;
}

void save_grid(const std::vector<cv::Mat>& tiles, int columns, const fs::path& path) {
    const int rows = static_cast<int>((tiles.size() + columns - 1) / columns);
    cv::Mat grid(rows * tiles.front().rows, columns * tiles.front().cols, CV_8UC3, cv::Scalar(45, 36, 29));
    for (size_t index = 0; index < tiles.size(); ++index) {
        const int row = static_cast<int>(index) / columns;
        const int col = static_cast<int>(index) % columns;
        tiles[index].copyTo(grid(cv::Rect(col * tiles[index].cols, row * tiles[index].rows, tiles[index].cols, tiles[index].rows)));
    }
    if (!cv::imwrite(path.string(), grid)) throw std::runtime_error("No se pudo guardar " + path.string());
}

int main(int argc, char** argv) {
    const fs::path project_dir = fs::path(__FILE__).parent_path().parent_path().parent_path();
    const fs::path published_assets = project_dir / "assets";
    const fs::path local_figures = project_dir / "Figuras" / "4_Segmentacion_Y_Descripcion_De_Regiones";
    fs::path output_dir = argc > 1 ? argv[1] : (fs::exists(published_assets) ? published_assets / "10_segmentacion" : local_figures);
    fs::create_directories(output_dir);

    const cv::Mat mask = make_region_mask();
    cv::Mat labels, stats, centroids;
    const int count = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(mask.clone(), contours, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
    cv::Mat colored = cv::Mat::zeros(mask.size(), CV_8UC3);
    const std::vector<cv::Vec3b> palette = {{235, 170, 60}, {120, 205, 75}, {70, 145, 225}, {210, 100, 190}, {200, 200, 70}};
    for (int label = 1; label < count; ++label) {
        cv::Mat region = labels == label;
        colored.setTo(palette[(label - 1) % palette.size()], region);
        const int x = stats.at<int>(label, cv::CC_STAT_LEFT), y = stats.at<int>(label, cv::CC_STAT_TOP);
        const int width = stats.at<int>(label, cv::CC_STAT_WIDTH), height = stats.at<int>(label, cv::CC_STAT_HEIGHT);
        const cv::Point center(static_cast<int>(std::round(centroids.at<double>(label, 0))), static_cast<int>(std::round(centroids.at<double>(label, 1))));
        cv::rectangle(colored, {x, y}, {x + width - 1, y + height - 1}, cv::Scalar(245, 245, 245), 1);
        cv::putText(colored, std::to_string(label), center, cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(30, 25, 20), 2, cv::LINE_AA);
    }
    cv::Mat contour_view;
    cv::cvtColor(mask, contour_view, cv::COLOR_GRAY2BGR);
    cv::drawContours(contour_view, contours, -1, cv::Scalar(250, 210, 40), 2);
    for (size_t index = 0; index < contours.size(); ++index) {
        const cv::Moments moment = cv::moments(contours[index]);
        if (moment.m00 != 0.0) {
            const cv::Point center(static_cast<int>(std::round(moment.m10 / moment.m00)), static_cast<int>(std::round(moment.m01 / moment.m00)));
            cv::putText(contour_view, std::to_string(index), center, cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(25, 20, 15), 2, cv::LINE_AA);
        }
    }
    save_grid({tile("Mascara binaria", mask), tile("Componentes conectados (conectividad 8)", colored),
               tile("Contornos RETR_TREE (indice por frontera)", contour_view)}, 2, output_dir / "3_Componentes_Y_Contornos.png");

    const cv::Mat gray = make_hough_image();
    cv::Mat edges;
    cv::Canny(gray, edges, 55, 135);
    std::vector<cv::Vec4i> lines;
    cv::HoughLinesP(edges, lines, 1, CV_PI / 180, 28, 42, 16);
    cv::Mat lines_view;
    cv::cvtColor(gray, lines_view, cv::COLOR_GRAY2BGR);
    for (const auto& line : lines) cv::line(lines_view, {line[0], line[1]}, {line[2], line[3]}, cv::Scalar(245, 60, 40), 2, cv::LINE_AA);
    std::vector<cv::Vec3f> circles;
    cv::HoughCircles(gray, circles, cv::HOUGH_GRADIENT, 1.2, 45, 110, 27, 20, 50);
    cv::Mat circles_view;
    cv::cvtColor(gray, circles_view, cv::COLOR_GRAY2BGR);
    for (const auto& circle : circles) {
        const cv::Point center(cvRound(circle[0]), cvRound(circle[1]));
        const int radius = cvRound(circle[2]);
        cv::circle(circles_view, center, radius, cv::Scalar(100, 210, 40), 2, cv::LINE_AA);
        cv::circle(circles_view, center, 2, cv::Scalar(60, 60, 245), 2, cv::LINE_AA);
    }
    save_grid({tile("Imagen de entrada", gray), tile("Evidencia de borde: Canny", edges),
               tile("HoughLinesP: " + std::to_string(lines.size()) + " segmentos", lines_view),
               tile("HoughCircles: " + std::to_string(circles.size()) + " circulos", circles_view)}, 2,
              output_dir / "3_Hough_Lineas_Y_Circulos.png");

    std::ofstream csv(output_dir / "3_medidas_componentes_hough.csv");
    csv << "tipo,id,x_o_x1,y_o_y1,ancho_o_delta_x,alto_o_delta_y,area_o_radio,perimetro,centroide_x,centroide_y,relacion\n";
    csv << std::fixed << std::setprecision(2);
    std::cout << "Componentes de primer plano (conectividad 8): " << count - 1 << '\n';
    for (int label = 1; label < count; ++label) {
        const int x = stats.at<int>(label, cv::CC_STAT_LEFT), y = stats.at<int>(label, cv::CC_STAT_TOP);
        const int width = stats.at<int>(label, cv::CC_STAT_WIDTH), height = stats.at<int>(label, cv::CC_STAT_HEIGHT);
        const int area = stats.at<int>(label, cv::CC_STAT_AREA);
        const double cx = centroids.at<double>(label, 0), cy = centroids.at<double>(label, 1);
        std::cout << "  " << label << ": área=" << area << ", bbox=(" << x << ',' << y << ',' << width << ',' << height << "), centroide=(" << cx << ',' << cy << ")\n";
        csv << "componente," << label << ',' << x << ',' << y << ',' << width << ',' << height << ',' << area << ",," << cx << ',' << cy << ",\n";
    }
    std::cout << "Contornos (incluye frontera interior): " << contours.size() << '\n';
    for (size_t index = 0; index < contours.size(); ++index) {
        const cv::Rect box = cv::boundingRect(contours[index]);
        const cv::Moments moment = cv::moments(contours[index]);
        const double cx = moment.m00 != 0.0 ? moment.m10 / moment.m00 : 0.0;
        const double cy = moment.m00 != 0.0 ? moment.m01 / moment.m00 : 0.0;
        const double area = cv::contourArea(contours[index]);
        const double perimeter = cv::arcLength(contours[index], true);
        std::cout << "  " << index << ": area=" << area << ", perimetro=" << perimeter
                  << ", bbox=(" << box.x << ',' << box.y << ',' << box.width << ',' << box.height
                  << "), centroide=(" << cx << ',' << cy << "), padre=" << hierarchy[index][3] << '\n';
        csv << "contorno," << index << ',' << box.x << ',' << box.y << ',' << box.width << ',' << box.height
            << ',' << std::setprecision(1) << area << ',' << perimeter << ',' << std::setprecision(2) << cx << ',' << cy
            << ",padre=" << hierarchy[index][3] << '\n';
    }
    for (size_t index = 0; index < lines.size(); ++index) {
        const auto& line = lines[index];
        csv << "linea_hough," << index << ',' << line[0] << ',' << line[1] << ',' << line[2] - line[0] << ',' << line[3] - line[1] << ",,,,,segmento; extremo final x2 y2\n";
    }
    for (size_t index = 0; index < circles.size(); ++index) {
        const auto& circle = circles[index];
        csv << "circulo_hough," << index << ',' << cvRound(circle[0]) << ',' << cvRound(circle[1]) << ",,," << cvRound(circle[2]) << ",," << cvRound(circle[0]) << ',' << cvRound(circle[1]) << ",centro y radio\n";
    }
    std::cout << "Segmentos Hough: " << lines.size() << "; círculos Hough: " << circles.size() << '\n';
    std::cout << "Figuras y CSV: " << output_dir << '\n';
    return 0;
}
