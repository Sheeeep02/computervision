#include <opencv2/opencv.hpp>
#include <opencv2/geometry.hpp>   // OpenCV 5 里 contourArea / convexHull / pointPolygonTest 在这里
#include <iostream>
#include <vector>
#include <cmath>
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

    string path = "C:\\Users\\gongc\\WorkBuddy\\2026-10-29-11-20-23\\opencv-demo\\pic\\ex3.jpg";
    Mat src0 = imread(path);
    if (src0.empty())
    {
        cout << "图片读取失败，请检查路径: " << path << endl;
        return -1;
    }

    // ---------------- 0. 放大 4 倍 ----------------
    // 原图只有 108x48，边缘只有 1~2 像素宽，直线定位误差放大会非常明显。
    // 先插值放大再检测，边缘变宽、霍夫拟合更准，画出来的线也更贴合。
    const int SCALE = 4;
    Mat src;
    resize(src0, src, Size(src0.cols * SCALE, src0.rows * SCALE), 0, 0, INTER_CUBIC);
    cout << "处理尺寸: " << src.cols << " x " << src.rows << " (原图 " << src0.cols << "x" << src0.rows << ")" << endl;

    Mat gray;
    cvtColor(src, gray, COLOR_BGR2GRAY);

    // ---------------- 1. 二值化后对掩膜求边缘 ----------------
    // 直接对灰度图做 Canny 会把零件外圈的阴影/光晕当边缘，线会偏到零件外面；
    // 先分出零件（白色实心块），再对它求边缘，边缘就严格落在零件边界上。
    Mat binary;
    threshold(gray, binary, 100, 255, THRESH_BINARY);

    Mat edges;
    Canny(binary, edges, 50, 150);

    // ---------------- 2. 霍夫直线 ----------------
    vector<Vec4i> lines;
    HoughLinesP(edges, lines, 1, CV_PI / 180,
                40,              // 投票阈值（放大后像素多，可适当提高）
                22 * SCALE,      // 最短线段
                8 * SCALE);      // 允许的最大断裂

    // ---------------- 3. 合并共线线段 ----------------
    // 霍夫常把同一条边检成几段，这里把角度相近、垂直距离很近的合成一条
    struct Seg { Point2f a, b; };
    vector<Seg> segs;
    for (size_t i = 0; i < lines.size(); i++)
    {
        double len = hypot(lines[i][2] - lines[i][0], lines[i][3] - lines[i][1]);
        if (len < 22.0 * SCALE) continue;
        segs.push_back({ Point2f(lines[i][0], lines[i][1]), Point2f(lines[i][2], lines[i][3]) });
    }

    vector<Seg> merged;
    vector<bool> used(segs.size(), false);

    for (size_t i = 0; i < segs.size(); i++)
    {
        if (used[i]) continue;
        Seg m = segs[i];
        used[i] = true;
        double angI = atan2(m.b.y - m.a.y, m.b.x - m.a.x);

        for (size_t j = i + 1; j < segs.size(); j++)
        {
            if (used[j]) continue;
            double angJ = atan2(segs[j].b.y - segs[j].a.y, segs[j].b.x - segs[j].a.x);

            double dAng = fabs(angI - angJ);          // 角度差 < 8° 视为平行
            if (dAng > CV_PI) dAng = 2 * CV_PI - dAng;
            if (dAng > 8 * CV_PI / 180) continue;

            Point2f mid((segs[j].a.x + segs[j].b.x) / 2, (segs[j].a.y + segs[j].b.y) / 2);
            double vx = m.b.x - m.a.x, vy = m.b.y - m.a.y;
            double L = hypot(vx, vy);
            double dist = fabs(vy * (mid.x - m.a.x) - vx * (mid.y - m.a.y)) / L;
            if (dist > 6.0 * SCALE) continue;         // 垂直间距够近

            double ux = vx / L, uy = vy / L;

            // 还要满足"共线且相邻"：线段 j 在直线方向上的投影区间，
            // 必须与 m 的区间重叠或间隔很小，否则会把相隔很远的碎段连成假长线
            double tj1 = (segs[j].a.x - m.a.x) * ux + (segs[j].a.y - m.a.y) * uy;
            double tj2 = (segs[j].b.x - m.a.x) * ux + (segs[j].b.y - m.a.y) * uy;
            double jmin = min(tj1, tj2), jmax = max(tj1, tj2);
            double gap = max(jmin - L, 0.0 - jmax);   // >0 表示区间之间有空隙
            if (gap > 25.0 * SCALE) continue;         // 间隔太大，不是同一条边

            Point2f cand[4] = { m.a, m.b, segs[j].a, segs[j].b };
            double tmin = 1e9, tmax = -1e9;
            Point2f pmin = m.a, pmax = m.b;
            for (int k = 0; k < 4; k++)
            {
                double t = (cand[k].x - m.a.x) * ux + (cand[k].y - m.a.y) * uy;
                if (t < tmin) { tmin = t; pmin = cand[k]; }
                if (t > tmax) { tmax = t; pmax = cand[k]; }
            }
            m.a = pmin;
            m.b = pmax;
            used[j] = true;
        }
        merged.push_back(m);
    }

    // ---------------- 3.5 支持度校验 ----------------
    // 霍夫有时会把几段不相干的边缘"拼"成一条很长的假直线。
    // 校验方法：沿直线逐像素采样，统计真正踩到边缘像素的比例，太低就丢掉。
    auto lineSupport = [&](Point2f a, Point2f b) {
        double L = hypot(b.x - a.x, b.y - a.y);
        if (L < 1) return 0.0;
        int total = 0, hit = 0;
        for (double t = 0; t <= L; t += 1.0)
        {
            int x = cvRound(a.x + (b.x - a.x) / L * t);
            int y = cvRound(a.y + (b.y - a.y) / L * t);
            if (x < 1 || y < 1 || x >= edges.cols - 1 || y >= edges.rows - 1) continue;
            total++;
            bool found = false;
            for (int dy = -1; dy <= 1 && !found; dy++)
                for (int dx = -1; dx <= 1 && !found; dx++)
                    if (edges.at<uchar>(y + dy, x + dx)) found = true;
            if (found) hit++;
        }
        return total > 0 ? (double)hit / total : 0.0;
    };

    vector<Seg> valid;
    for (size_t i = 0; i < merged.size(); i++)
    {
        double sup = lineSupport(merged[i].a, merged[i].b);
        printf("  线(%.0f,%.0f)-(%.0f,%.0f) 支持度 %.2f\n", merged[i].a.x, merged[i].a.y, merged[i].b.x, merged[i].b.y, sup);
        if (sup < 0.80) continue;      // 只有 80% 以上的点踩在边缘上才算真边
        valid.push_back(merged[i]);
    }
    merged.swap(valid);

    // ---------------- 3.6 沿线生长，补齐两端 ----------------
    // 霍夫检出的线段常常只覆盖边的一部分（尤其边角处），
    // 这里让每条线沿自身方向继续延伸，只要还能踩到边缘就继续走，
    // 连续 3 个像素踩空（或超出设定长度）就停下。
    auto onEdge = [&](Point2f p) {
        int x = cvRound(p.x), y = cvRound(p.y);
        if (x < 1 || y < 1 || x >= edges.cols - 1 || y >= edges.rows - 1) return false;
        for (int dy = -2; dy <= 2; dy++)
            for (int dx = -2; dx <= 2; dx++)
                if (edges.at<uchar>(y + dy, x + dx)) return true;
        return false;
    };

    for (size_t i = 0; i < merged.size(); i++)
    {
        Point2f a = merged[i].a, b = merged[i].b;
        double L = hypot(b.x - a.x, b.y - a.y);
        if (L < 1) continue;
        Point2f dir((b.x - a.x) / L, (b.y - a.y) / L);

        // 向 b 端延伸
        double ext = 0, miss = 0;
        while (ext < 200 && miss < 4)
        {
            Point2f q(b.x + dir.x * (ext + 1), b.y + dir.y * (ext + 1));
            if (onEdge(q)) { ext += 1; miss = 0; }
            else { ext += 1; miss += 1; }
        }
        b = Point2f(b.x + dir.x * (ext - miss), b.y + dir.y * (ext - miss));

        // 向 a 端延伸
        ext = 0; miss = 0;
        while (ext < 200 && miss < 4)
        {
            Point2f q(a.x - dir.x * (ext + 1), a.y - dir.y * (ext + 1));
            if (onEdge(q)) { ext += 1; miss = 0; }
            else { ext += 1; miss += 1; }
        }
        a = Point2f(a.x - dir.x * (ext - miss), a.y - dir.y * (ext - miss));

        merged[i].a = a;
        merged[i].b = b;
    }

    // ---------------- 3.7 亚像素对齐 ----------------
    // 拟合出的直线可能整体偏 1~2 像素（压不住边缘），
    // 在垂直方向 ±3 像素内搜索，取"踩中边缘最多"的偏移量，把线精确压到边缘上。
    for (size_t i = 0; i < merged.size(); i++)
    {
        Point2f a = merged[i].a, b = merged[i].b;
        double L = hypot(b.x - a.x, b.y - a.y);
        if (L < 1) continue;
        Point2f n(-(b.y - a.y) / L, (b.x - a.x) / L);   // 垂直方向

        double bestScore = -1, bestOff = 0;
        for (double off = -3; off <= 3; off += 0.5)
        {
            Point2f a2(a.x + n.x * off, a.y + n.y * off);
            Point2f b2(b.x + n.x * off, b.y + n.y * off);
            double sup = lineSupport(a2, b2);
            if (sup > bestScore + 1e-6 || (fabs(sup - bestScore) < 1e-6 && fabs(off) < fabs(bestOff)))
            {
                bestScore = sup;
                bestOff = off;
            }
        }
        merged[i].a = Point2f(a.x + n.x * bestOff, a.y + n.y * bestOff);
        merged[i].b = Point2f(b.x + n.x * bestOff, b.y + n.y * bestOff);
    }

    // ---------------- 4. 只裁掉伸出零件的部分 ----------------
    vector<vector<Point>> cs;
    findContours(binary, cs, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    vector<Point> outline;                 // 用真实外轮廓当"剪刀"，比凸包贴得紧（圆角处不会外扩）
    if (!cs.empty())
    {
        size_t best = 0;
        for (size_t i = 1; i < cs.size(); i++)
            if (contourArea(cs[i]) > contourArea(cs[best])) best = i;
        outline = cs[best];
    }

    if (outline.size() >= 3)
    {
        for (size_t i = 0; i < merged.size(); i++)
        {
            Point2f a = merged[i].a, b = merged[i].b;
            double L = hypot(b.x - a.x, b.y - a.y);
            if (L < 1e-6) continue;
            double ux = (b.x - a.x) / L, uy = (b.y - a.y) / L;

            double tmin = 1e9, tmax = -1e9;
            for (double t = 0; t <= L; t += 0.5)      // 只在原线段范围内采样，不向外延长
            {
                Point2f p(a.x + ux * t, a.y + uy * t);
                if (pointPolygonTest(outline, p, true) >= -2.0)
                {
                    if (t < tmin) tmin = t;
                    if (t > tmax) tmax = t;
                }
            }
            if (tmax > tmin)
            {
                merged[i].a = Point2f(a.x + ux * tmin, a.y + uy * tmin);
                merged[i].b = Point2f(a.x + ux * tmax, a.y + uy * tmax);
            }
        }
    }

    // ---------------- 5. 画线 ----------------
    Mat result = src.clone();
    Scalar yellow(0, 255, 255);
    int n = 0;

    for (size_t i = 0; i < merged.size(); i++)
    {
        double len = hypot(merged[i].b.x - merged[i].a.x, merged[i].b.y - merged[i].a.y);
        if (len < 20 * SCALE) continue;

        n++;
        line(result, merged[i].a, merged[i].b, yellow, 2, LINE_AA);

        double ang = atan2(merged[i].b.y - merged[i].a.y, merged[i].b.x - merged[i].a.x) * 180.0 / CV_PI;
        printf("直线%d: (%.0f,%.0f)-(%.0f,%.0f)  长度 %.1f  角度 %.1f°\n",
               n, merged[i].a.x, merged[i].a.y, merged[i].b.x, merged[i].b.y, len, ang);
    }
    cout << "画出直线数: " << n << endl;

    // ---------------- 6. 显示 ----------------
    namedWindow("src", WINDOW_NORMAL);
    resizeWindow("src", 864, 384);   // 432x192 放大 2 倍显示，方便看清楚
    imshow("src", result);

    imwrite("C:\\Users\\gongc\\WorkBuddy\\2026-10-29-11-20-23\\opencv-demo\\pic\\ex4_hough.png", result);

    waitKey(0);
    return 0;
}
