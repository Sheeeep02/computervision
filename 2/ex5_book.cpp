#include <opencv2/opencv.hpp>
#include <opencv2/geometry.hpp>   // OpenCV 5 里 getRotationMatrix2D 等几何函数在这里
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>

#ifdef _WIN32
#include <windows.h>
#endif

using namespace cv;
using namespace std;

int main()
{
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif

    string path = "C:\\Users\\gongc\\WorkBuddy\\2026-10-29-11-20-23\\opencv-demo\\pic\\book.jpg";
    Mat src = imread(path);
    if (src.empty())
    {
        cout << "图片读取失败，请检查路径: " << path << endl;
        return -1;
    }
    cout << "原图尺寸: " << src.cols << " x " << src.rows << endl;

    // ---------------- 1. 用色相把书本分出来 ----------------
    // 桌面是木色（H≈19），书本是蓝色（H≈102），明暗范围重叠，只能用色相区分。
    // 转到 HSV 后对 H/S/V 三个通道同时做阈值（inRange 相当于三次 threshold 再取与）。
    Mat hsv;
    cvtColor(src, hsv, COLOR_BGR2HSV);

    Mat mask;
    inRange(hsv, Scalar(90, 60, 40), Scalar(135, 255, 255), mask);

    // ---------------- 2. 边缘 + 霍夫直线，求倾斜角 ----------------
    Mat edges;
    Canny(mask, edges, 50, 150);

    vector<Vec4i> lines;
    HoughLinesP(edges, lines, 1, CV_PI / 180,
                60,      // 投票阈值
                150,     // 最短线段：书的边很长，短的一律不要
                20);     // 允许断裂

    cout << "检出长直线: " << lines.size() << " 条" << endl;

    // 每条线的角度折算到 (-45,45]，按长度加权平均，得到整体倾斜角
    // 原理：书的四条边要么接近水平、要么接近垂直，折算后会聚到同一个角度附近
    struct AngleLen { double ang, len; };
    vector<AngleLen> al;

    for (size_t i = 0; i < lines.size(); i++)
    {
        double dx = lines[i][2] - lines[i][0];
        double dy = lines[i][3] - lines[i][1];
        double len = hypot(dx, dy);
        double ang = atan2(dy, dx) * 180.0 / CV_PI;

        // 跳过贴着画布边界的假线（画布边框会被 Canny 当成边缘）
        if (len > 0.9 * src.cols && (fabs(ang) < 1 || fabs(fabs(ang) - 90) < 1)) continue;

        while (ang <= -45) ang += 90;
        while (ang > 45) ang -= 90;

        printf("  线%d: 长度 %.0f  角度 %.1f°\n", (int)i, len, ang);
        al.push_back({ ang, len });
    }

    if (al.empty())
    {
        cout << "没检测到足够长的直线" << endl;
        return -1;
    }

    // 取"加权中位数"而不是平均值：
    // 书封面上的图案（那道斜着的白飘带、小图）也会产生直线，
    // 这些离群角度会把平均值拉偏（本图平均值 -14.5°，真值 -18.4°），中位数则不受影响。
    sort(al.begin(), al.end(), [](const AngleLen &a, const AngleLen &b) { return a.ang < b.ang; });

    double totalW = 0;
    for (size_t i = 0; i < al.size(); i++) totalW += al[i].len;

    double acc = 0, angle = al[0].ang;
    for (size_t i = 0; i < al.size(); i++)
    {
        acc += al[i].len;
        if (acc >= totalW * 0.5) { angle = al[i].ang; break; }
    }
    cout << "估计倾斜角(加权中位数): " << angle << "°" << endl;

    // ---------------- 3. 旋转 ----------------
    Point2f center(src.cols / 2.0f, src.rows / 2.0f);
    Mat M = getRotationMatrix2D(center, angle, 1.0);

    Mat rotated;
    warpAffine(src, rotated, M, src.size(), INTER_CUBIC, BORDER_CONSTANT, Scalar(255, 255, 255));

    // ---------------- 4. 裁剪：用连通域外接框把画面收紧 ----------------
    Mat hsv2, mask2;
    cvtColor(rotated, hsv2, COLOR_BGR2HSV);
    inRange(hsv2, Scalar(90, 60, 40), Scalar(135, 255, 255), mask2);

    Mat labels, stats, centroids;
    int n = connectedComponentsWithStats(mask2, labels, stats, centroids, 8, CV_32S);

    int minX = rotated.cols, minY = rotated.rows, maxX = 0, maxY = 0;
    for (int i = 1; i < n; i++)
    {
        if (stats.at<int>(i, CC_STAT_AREA) < 500) continue;   // 忽略零星反光噪点
        int x = stats.at<int>(i, CC_STAT_LEFT);
        int y = stats.at<int>(i, CC_STAT_TOP);
        int w = stats.at<int>(i, CC_STAT_WIDTH);
        int h = stats.at<int>(i, CC_STAT_HEIGHT);
        minX = min(minX, x); minY = min(minY, y);
        maxX = max(maxX, x + w); maxY = max(maxY, y + h);
    }

    Mat result = rotated;
    if (maxX > minX && maxY > minY)
    {
        Rect r(minX, minY, maxX - minX, maxY - minY);
        result = rotated(r).clone();
        cout << "裁剪矩形: (" << r.x << "," << r.y << ") " << r.width << "x" << r.height << endl;
    }

    cout << "结果尺寸: " << result.cols << " x " << result.rows << endl;

    // ---------------- 5. 显示 / 保存 ----------------
    namedWindow("before", WINDOW_NORMAL); resizeWindow("before", 400, 540);
    imshow("before", src);
    namedWindow("after", WINDOW_NORMAL);  resizeWindow("after", 400, 540);
    imshow("after", result);

    imwrite("C:\\Users\\gongc\\WorkBuddy\\2026-10-29-11-20-23\\opencv-demo\\pic\\ex5_book_result.png", result);
    imwrite("C:\\Users\\gongc\\WorkBuddy\\2026-10-29-11-20-23\\opencv-demo\\pic\\ex5_book_mask.png", mask);

    waitKey(0);
    return 0;
}
