#include "config.h"
#include <immintrin.h>

float hsum(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 h = _mm_hadd_ps(lo, lo);
    h = _mm_hadd_ps(h, h);
    return _mm_cvtss_f32(h);
}

float solveAVX_Naive(const vector<float>& hA, const vector<float>& hB,
    const vector<float>& qA, const vector<float>& qB) {
    float globalMin = INF;
    __m256 mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));

    for (int i = 0; i <= N - M; i++) {
        __m256 vSum = _mm256_setzero_ps();
        int j = 0;
        for (; j <= M - 8; j += 8) {
            __m256 va = _mm256_loadu_ps(&hA[i + j]); __m256 vqa = _mm256_loadu_ps(&qA[j]);
            __m256 vb = _mm256_loadu_ps(&hB[i + j]); __m256 vqb = _mm256_loadu_ps(&qB[j]);
            vSum = _mm256_add_ps(vSum, _mm256_add_ps(
                _mm256_and_ps(_mm256_sub_ps(va, vqa), mask),
                _mm256_and_ps(_mm256_sub_ps(vb, vqb), mask)
            ));
        }
        float d = hsum(vSum);
        for (; j < M; j++) d += abs(hA[i + j] - qA[j]) + abs(hB[i + j] - qB[j]);
        if (d < globalMin) globalMin = d;
    }
    _mm256_zeroupper();
    return globalMin;
}

float solveAVX_Opt(const vector<float>& hA, const vector<float>& hB,
    const vector<float>& qA, const vector<float>& qB) {
    float globalMin = INF;
    __m256 mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));

    for (int i = 0; i <= N - M; i++) {
        __m256 vSum = _mm256_setzero_ps();
        int j = 0;
        bool pruned = false;
        for (; j <= M - 8; j += 8) {
            __m256 va = _mm256_loadu_ps(&hA[i + j]); __m256 vqa = _mm256_loadu_ps(&qA[j]);
            __m256 vb = _mm256_loadu_ps(&hB[i + j]); __m256 vqb = _mm256_loadu_ps(&qB[j]);
            vSum = _mm256_add_ps(vSum, _mm256_add_ps(
                _mm256_and_ps(_mm256_sub_ps(va, vqa), mask),
                _mm256_and_ps(_mm256_sub_ps(vb, vqb), mask)
            ));
            if (j > 0 && j % 128 == 0) {
                if (hsum(vSum) >= globalMin) { pruned = true; break; }
            }
        }
        if (pruned) continue;
        float d = hsum(vSum);
        for (; j < M; j++) d += abs(hA[i + j] - qA[j]) + abs(hB[i + j] - qB[j]);
        if (d < globalMin) globalMin = d;
    }
    //_mm256_zeroupper();
    return globalMin;
}

int main(int argc, char** argv) {
    if (argc > 1) N = atoi(argv[1]);
    vector<float> hA, hB, qA, qB;
    generateData(hA, hB, qA, qB);

    // Set this manually based on your sequential run (e.g., 0.5s) to check speedup
    double seqTime = 0.94;

    auto t1 = chrono::high_resolution_clock::now();
    float r1 = solveAVX_Naive(hA, hB, qA, qB);
    auto t2 = chrono::high_resolution_clock::now();
    printStats("AVX Naive", chrono::duration<double>(t2 - t1).count(), r1, seqTime);

    t1 = chrono::high_resolution_clock::now();
    float r2 = solveAVX_Opt(hA, hB, qA, qB);
    t2 = chrono::high_resolution_clock::now();
    printStats("AVX Optimized", chrono::duration<double>(t2 - t1).count(), r2, seqTime);
    return 0;
}