#include "config.h"
#include <thread>
#include <mutex>
#include <atomic>

atomic<float> globalMin(INF);

void workerNaive(int start, int end, const vector<float>& hA, const vector<float>& hB,
    const vector<float>& qA, const vector<float>& qB, float& res) {
    float m = INF;
    for (int i = start; i < end; i++) {
        float d = 0;
        for (int j = 0; j < M; j++) d += abs(hA[i + j] - qA[j]) + abs(hB[i + j] - qB[j]);
        if (d < m) m = d;
    }
    res = m;
}

void workerOpt(int start, int end, const vector<float>& hA, const vector<float>& hB,
    const vector<float>& qA, const vector<float>& qB) {
    float m = INF;
    for (int i = start; i < end; i++) {
        float thresh = globalMin.load(memory_order_relaxed);
        float d = 0;
        for (int j = 0; j < M; j++) {
            d += abs(hA[i + j] - qA[j]) + abs(hB[i + j] - qB[j]);
            if (d >= thresh) break;
        }
        if (d < m) {
            m = d;
            float prev = globalMin.load();
            while (m < prev) if (globalMin.compare_exchange_weak(prev, m)) break;
        }
    }
}


int main(int argc, char** argv) {
    if (argc > 1) N = atoi(argv[1]);
    vector<float> hA, hB, qA, qB;
    generateData(hA, hB, qA, qB);
    int P = (argc > 2) ? atoi(argv[2]) : thread::hardware_concurrency();


    vector<thread> pool;
    vector<float> res(P);
    int chunk = (N - M) / P;

    auto t1 = chrono::high_resolution_clock::now();
    for (int i = 0; i < P; i++) pool.emplace_back(workerNaive, i * chunk, (i == P - 1) ? N - M : (i + 1) * chunk, cref(hA), cref(hB), cref(qA), cref(qB), ref(res[i]));
    for (auto& t : pool) t.join();
    float finalRes = INF; for (float f : res) if (f < finalRes) finalRes = f;
    auto t2 = chrono::high_resolution_clock::now();
    printStats("MT Naive", chrono::duration<double>(t2 - t1).count(), finalRes, 0.94);

    pool.clear();
    // Reset the global for the second run
    globalMin = INF;
    t1 = chrono::high_resolution_clock::now();
    for (int i = 0; i < P; i++) pool.emplace_back(workerOpt, i * chunk, (i == P - 1) ? N - M : (i + 1) * chunk, cref(hA), cref(hB), cref(qA), cref(qB));
    for (auto& t : pool) t.join();
    t2 = chrono::high_resolution_clock::now();
    printStats("MT Optimized", chrono::duration<double>(t2 - t1).count(), globalMin.load(), 0.94);
    return 0;
}