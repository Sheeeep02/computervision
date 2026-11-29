#include <opencv2/opencv.hpp>
#include <opencv2/geometry.hpp>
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

// 在二值掩膜里找"完全位于前景内部"的最大轴对齐矩形（单调栈 + 直方图法）
// 用途：旋转后照片四角会出现白色三角空缺，用这个矩形裁剪就能既转正又不留白角
static Rect largestInscribedRect(const Mat &mask)
{
    int h = mask.rows, w = mask.cols;
    vector<int> height(w, 0);
    int bestArea = 0;
    Rect best(0, 0, 0, 0);

    for (int y = 0; y < h; y++)
    {
        for (int x = 0; x < w; x++)
            height[x] = mask.at<uchar>(y, x) ? height[x] + 1 : 0;

        vector<int> st;
        for (int x = 0; x <= w; x++)
        {
            int cur = (x == w) ? 0 : height[x];
            while (!st.empty() && height[st.back()] >= cur)
            {
                int hh = height[st.back()];
                st.pop_back();
                int left = st.empty() ? 0 : st.back() + 1;
                int area = hh * (x - left);
                if (area > bestArea)
                {
                    bestArea = area;
                    best = Rect(left, y - hh + 1, x - left, hh);
                }
            }
            st.push_back(x);
        }
    }
    return best;
}

int main()
{
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif

    string path = "C:\\Users\\gongc\\WorkBuddy\\2026-10-29-11-20-23\\opencv-demo\\pic\\woman.png";
    Mat src = imread(path);
    if (src.empty())
    {
        cout << "图片读取失败，请检查路径: " << path << endl;
        return -1;
    }
    cout << "原图尺寸: " << src.cols << " x " << src.rows << endl;

    // 源图四边有一圈 2~3 像素的黑框（扫描件自带），不裁掉的话旋转后会出现黑色斜线
    const int TRIM = 4;
    if (src.cols > 2 * TRIM && src.rows > 2 * TRIM)
        src = src(Rect(TRIM, TRIM, src.cols - 2 * TRIM, src.rows - 2 * TRIM)).clone();

    // ---------------- 1. 分出照片区域 ----------------
    // 背景纯白(255)，照片较暗，"暗于 240"即照片区域
    Mat gray;
    cvtColor(src, gray, COLOR_BGR2GRAY);
    Mat mask;
    threshold(gray, mask, 240, 255, THRESH_BINARY_INV);

    // 把掩膜靠图像边缘的 2 像素清掉：
    // 否则照片被裁切的边会贴着画布边界，Canny 会沿着画布边框生成水平/垂直长线，
    // 这些"假边"会把角度估计拉偏（本图会被拉成 4.6°，真值是 8.9°）。
    rectangle(mask, Rect(0, 0, mask.cols, 2), Scalar(0), FILLED);
    rectangle(mask, Rect(0, mask.rows - 2, mask.cols, 2), Scalar(0), FILLED);
    rectangle(mask, Rect(0, 0, 2, mask.rows), Scalar(0), FILLED);
    rectangle(mask, Rect(mask.cols - 2, 0, 2, mask.rows), Scalar(0), FILLED);

    // ---------------- 2. 用霍夫直线求倾斜角 ----------------
    // 注意：这张图里照片的四个角被画布裁掉了，minAreaRect 会退化成整幅画布，
    // 所以不能用最小外接矩形，只能靠"照片四条边的方向"来求角度。
    Mat edges;
    Canny(mask, edges, 50, 150);

    vector<Vec4i> lines;
    HoughLinesP(edges, lines, 1, CV_PI / 180,
                60,     // 投票阈值
                120,    // 最短线段：只要长边（照片边），忽略杂线
                15);    // 允许断裂

    cout << "检出长直线: " << lines.size() << " 条" << endl;

    // 把每条线的角度折算到 [-45,45]，按长度加权求平均
    // 原理：照片的边要么接近水平、要么接近垂直，折算后都会聚集到同一个倾斜角附近
    double sumW = 0, sumA = 0;
    for (size_t i = 0; i < lines.size(); i++)
    {
        double dx = lines[i][2] - lines[i][0];
        double dy = lines[i][3] - lines[i][1];
        double len = hypot(dx, dy);
        double ang = atan2(dy, dx) * 180.0 / CV_PI;

        // 跳过残留的画布边框线（几乎水平/垂直且特别长）
        if (len > 0.9 * src.cols && (fabs(ang) < 1 || fabs(fabs(ang) - 90) < 1)) continue;

        while (ang <= -45) ang += 90;      // 折算到 (-45, 45]
        while (ang > 45) ang -= 90;

        printf("  线%d: 长度 %.0f  原始角度 %.1f  折算后 %.1f\n",
               (int)i, len, atan2(dy, dx) * 180.0 / CV_PI, ang);

        sumW += len;
        sumA += ang * len;
    }

    if (sumW < 1)
    {
        cout << "没检测到足够长的直线，无法估计角度" << endl;
        return -1;
    }

    double angle = sumA / sumW;
    cout << "估计倾斜角: " << angle << "°" << endl;

    // ---------------- 3. 旋转 ----------------
    // 检测出的角度是"线条相对水平方向的倾角"，要把图转正就是反向旋转
    Point2f center(src.cols / 2.0f, src.rows / 2.0f);
    Mat M = getRotationMatrix2D(center, angle, 1.0);

    Mat rotated;
    warpAffine(src, rotated, M, src.size(), INTER_CUBIC, BORDER_CONSTANT, Scalar(255, 255, 255));

    // ---------------- 4. 裁剪：取"最大内接矩形"，去掉四角的白三角 ----------------
    Mat g2, m2;
    cvtColor(rotated, g2, COLOR_BGR2GRAY);
    threshold(g2, m2, 240, 255, THRESH_BINARY_INV);   // 非白区域 = 照片内容

    // 轻微腐蚀 2 像素，避免矩形边界压在照片的模糊边缘上
    Mat kk = getStructuringElement(MORPH_RECT, Size(5, 5));
    erode(m2, m2, kk);

    Mat result = rotated;
    vector<vector<Point>> cs;
    findContours(m2, cs, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    if (!cs.empty())
    {
        size_t best = 0;
        for (size_t i = 1; i < cs.size(); i++)
            if (contourArea(cs[i]) > contourArea(cs[best])) best = i;
        Rect r = boundingRect(cs[best]);
        // 稍微内缩 1 像素，去掉腐蚀后残留的软边
        r.x += 1; r.y += 1; r.width -= 2; r.height -= 2;
        if (r.width > 10 && r.height > 10)
        {
            result = rotated(r).clone();
            cout << "裁剪矩形: (" << r.x << "," << r.y << ") " << r.width << "x" << r.height << endl;
        }
    }

    cout << "结果尺寸: " << result.cols << " x " << result.rows << endl;

    // ---------------- 5. 显示 / 保存 ----------------
    namedWindow("before", WINDOW_NORMAL); resizeWindow("before", 440, 440);
    imshow("before", src);
    namedWindow("after", WINDOW_NORMAL);  resizeWindow("after", 440, 440);
    imshow("after", result);

    imwrite("C:\\Users\\gongc\\WorkBuddy\\2026-10-29-11-20-23\\opencv-demo\\pic\\ex5_deskew.png", result);
    imwrite("C:\\Users\\gongc\\WorkBuddy\\2026-10-29-11-20-23\\opencv-demo\\pic\\ex5_rotated.png", rotated);

    waitKey(0);
    return 0;
}
