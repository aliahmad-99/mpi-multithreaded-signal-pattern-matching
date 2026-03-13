#include "config.h"

// NAIVE
float solveNaive(const vector<float>& hA, const vector<float>& hB,
    const vector<float>& qA, const vector<float>& qB) {
    float minDst = INF;
    for (int i = 0; i <= N - M; i++) {
        float d = 0.0f;
        for (int j = 0; j < M; j++) d += abs(hA[i + j] - qA[j]) + abs(hB[i + j] - qB[j]);
        if (d < minDst) minDst = d;
    }
    return minDst;
}

// OPTIMIZED
float solveOpt(const vector<float>& hA, const vector<float>& hB,
    const vector<float>& qA, const vector<float>& qB) {
    float minDst = INF;
    for (int i = 0; i <= N - M; i++) {
        float d = 0.0f;
        for (int j = 0; j < M; j++) {
            d += abs(hA[i + j] - qA[j]) + abs(hB[i + j] - qB[j]);
            if (d >= minDst) break; // Optimization
        }
        if (d < minDst) minDst = d;
    }
    return minDst;
}

int main(int argc, char** argv) {
    if (argc > 1) N = atoi(argv[1]);
    vector<float> hA, hB, qA, qB;
    generateData(hA, hB, qA, qB);

    auto t1 = chrono::high_resolution_clock::now();
    float r1 = solveNaive(hA, hB, qA, qB);
    auto t2 = chrono::high_resolution_clock::now();
    double timeNaive = chrono::duration<double>(t2 - t1).count();
    printStats("Sequential Naive", timeNaive, r1);

    t1 = chrono::high_resolution_clock::now();
    float r2 = solveOpt(hA, hB, qA, qB);
    t2 = chrono::high_resolution_clock::now();
    printStats("Sequential Optimized", chrono::duration<double>(t2 - t1).count(), r2, timeNaive);

    return 0;
}