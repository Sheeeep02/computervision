#include <opencv2/opencv.hpp>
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

// 把线段沿自身方向延长到图像边界（这样黄线能像示例那样贯穿整幅图）
static void extendToBorder(Point2f p1, Point2f p2, int w, int h, Point2f &q1, Point2f &q2)
{
    double dx = p2.x - p1.x;
    double dy = p2.y - p1.y;
    double len = sqrt(dx * dx + dy * dy);
    if (len < 1e-6) { q1 = p1; q2 = p2; return; }
    dx /= len;
    dy /= len;

    // 分别向前、向后延伸足够长的距离
    double big = 2.0 * (w + h);
    q1 = Point2f(p1.x - dx * big, p1.y - dy * big);
    q2 = Point2f(p2.x + dx * big, p2.y + dy * big);
}

int main()
{
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif

    string path = "C:\\Users\\gongc\\WorkBuddy\\2026-10-29-11-20-23\\opencv-demo\\pic\\ex3.jpg";
    Mat src = imread(path);
    if (src.empty())
    {
        cout << "图片读取失败，请检查路径: " << path << endl;
        return -1;
    }
    cout << "图像尺寸: " << src.cols << " x " << src.rows << endl;

    Mat gray;
    cvtColor(src, gray, COLOR_BGR2GRAY);
    GaussianBlur(gray, gray, Size(3, 3), 0);

    // ---------------- 1. Canny 边缘检测 ----------------
    // 小图（108x48）梯度弱，阈值取低一些
    Mat edges;
    Canny(gray, edges, 30, 90);

    // ---------------- 2. 霍夫直线检测 ----------------
    vector<Vec4i> lines;
    HoughLinesP(edges, lines, 1, CV_PI / 180,
                20,    // 阈值：累加器投票数
                25,    // 最短线段长度（小图，不能太大）
                5);    // 同一直线允许的最大断裂长度

    cout << "检测到线段数: " << lines.size() << endl;

    // 打印出来方便调试参数
    for (size_t i = 0; i < lines.size(); i++)
    {
        double dx = lines[i][2] - lines[i][0];
        double dy = lines[i][3] - lines[i][1];
        double len = sqrt(dx * dx + dy * dy);
        double ang = atan2(dy, dx) * 180.0 / CV_PI;
        printf("  线段%d: (%d,%d)-(%d,%d)  长度 %.1f  角度 %.1f°\n",
               (int)i, lines[i][0], lines[i][1], lines[i][2], lines[i][3], len, ang);
    }

    // ---------------- 3. 挑出两条长边 ----------------
    // 先按长度从长到短排序
    sort(lines.begin(), lines.end(), [](const Vec4i &a, const Vec4i &b) {
        double la = hypot(a[2] - a[0], a[3] - a[1]);
        double lb = hypot(b[2] - b[0], b[3] - b[1]);
        return la > lb;
    });

    Mat result = src.clone();
    Scalar yellow(0, 255, 255);
    vector<Vec4i> picked;

    for (size_t i = 0; i < lines.size() && picked.size() < 2; i++)
    {
        Vec4i L = lines[i];
        double len = hypot(L[2] - L[0], L[3] - L[1]);
        if (len < 30) break;                         // 太短的不考虑

        double ang = atan2(L[3] - L[1], L[2] - L[0]) * 180.0 / CV_PI;

        bool ok = true;
        for (size_t k = 0; k < picked.size(); k++)
        {
            Vec4i P = picked[k];
            double pang = atan2(P[3] - P[1], P[2] - P[0]) * 180.0 / CV_PI;

            // 角度要接近（平行），且两条线的垂直间距要够大（才是零件的两侧边）
            if (fabs(ang - pang) > 12) { ok = false; break; }

            double dist = fabs((P[3] - P[1]) * (L[0] - P[0]) - (P[2] - P[0]) * (L[1] - P[1])) /
                          hypot(P[2] - P[0], P[3] - P[1]);
            if (dist < 15) { ok = false; break; }
        }
        if (ok) picked.push_back(L);
    }

    for (size_t i = 0; i < picked.size(); i++)
    {
        Point2f a(picked[i][0], picked[i][1]), b(picked[i][2], picked[i][3]);
        Point2f q1, q2;
        extendToBorder(a, b, result.cols, result.rows, q1, q2);
        line(result, q1, q2, yellow, 1, LINE_AA);
    }

    cout << "画出长边数: " << picked.size() << endl;

    // ---------------- 4. 显示两个窗口（放大，和示例一致） ----------------
    namedWindow("canny", WINDOW_NORMAL);
    resizeWindow("canny", 760, 340);
    imshow("canny", edges);

    namedWindow("src", WINDOW_NORMAL);
    resizeWindow("src", 760, 340);
    imshow("src", result);

    imwrite("C:\\Users\\gongc\\WorkBuddy\\2026-10-29-11-20-23\\opencv-demo\\pic\\ex3_canny.png", edges);
    imwrite("C:\\Users\\gongc\\WorkBuddy\\2026-10-29-11-20-23\\opencv-demo\\pic\\ex3_src.png", result);

    waitKey(0);
    return 0;
}
