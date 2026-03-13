#include "config.h"
#include <mpi.h>
#include <immintrin.h>
#include <thread>
#include <atomic>

float* allocAligned(size_t size) {
    void* ptr;
#ifdef _WIN32
    ptr = _aligned_malloc(size * sizeof(float), 32);
#else
    posix_memalign(&ptr, 32, size * sizeof(float));
#endif
    return (float*)ptr;
}

void freeAligned(float* ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

float avxAligned(const float* A, const float* B, const float* qA, const float* qB, float thresh) {
    __m256 vSum = _mm256_setzero_ps();
    __m256 mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    int j = 0;
    for (; j <= M - 8; j += 8) {
        __m256 vqa = _mm256_load_ps(qA + j);
        __m256 vqb = _mm256_load_ps(qB + j);
        __m256 diffA = _mm256_and_ps(_mm256_sub_ps(_mm256_loadu_ps(A + j), vqa), mask);
        __m256 diffB = _mm256_and_ps(_mm256_sub_ps(_mm256_loadu_ps(B + j), vqb), mask);
        vSum = _mm256_add_ps(vSum, _mm256_add_ps(diffA, diffB));
        if (j > 0 && j % 128 == 0) {
            __m128 lo = _mm256_castps256_ps128(vSum);
            __m128 hi = _mm256_extractf128_ps(vSum, 1);
            lo = _mm_add_ps(lo, hi);
            __m128 h = _mm_hadd_ps(lo, lo);
            h = _mm_hadd_ps(h, h);
            if (_mm_cvtss_f32(h) >= thresh) return INF;
        }
    }
    __m128 lo = _mm256_castps256_ps128(vSum);
    __m128 hi = _mm256_extractf128_ps(vSum, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 h = _mm_hadd_ps(lo, lo);
    h = _mm_hadd_ps(h, h);
    float d = _mm_cvtss_f32(h);
    for (; j < M; j++) d += abs(A[j] - qA[j]) + abs(B[j] - qB[j]);
    return d;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    if (argc > 1) N = atoi(argv[1]);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    float* qA = allocAligned(M), * qB = allocAligned(M);
    vector<float> hA, hB, lA, lB;
    if (rank == 0) {
        hA.resize(N); hB.resize(N);
        srand(50); for (int i = 0; i < N; i++) { hA[i] = rand() % 100; hB[i] = rand() % 100; }
        for (int i = 0; i < M; i++) { qA[i] = rand() % 100; qB[i] = rand() % 100; }
    }

    int chunk = N / size;
    lA.resize(chunk + M); lB.resize(chunk + M);

    if (rank == 0) {
        for (int i = 1; i < size; i++) {
            MPI_Send(&hA[i * chunk], chunk + M, MPI_FLOAT, i, 0, MPI_COMM_WORLD);
            MPI_Send(&hB[i * chunk], chunk + M, MPI_FLOAT, i, 1, MPI_COMM_WORLD);
        }
        copy(hA.begin(), hA.begin() + chunk + M, lA.begin());
        copy(hB.begin(), hB.begin() + chunk + M, lB.begin());
    }
    else {
        MPI_Recv(lA.data(), chunk + M, MPI_FLOAT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(lB.data(), chunk + M, MPI_FLOAT, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    MPI_Bcast(qA, M, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(qB, M, MPI_FLOAT, 0, MPI_COMM_WORLD);

    double t1 = MPI_Wtime();
    atomic<float> nodeMin(INF);
    int P = thread::hardware_concurrency();
    vector<thread> pool;

    for (int t = 0; t < P; t++) {
        int start = t * (chunk / P);
        int end = (t == P - 1) ? chunk : (t + 1) * (chunk / P);
        pool.emplace_back([&, start, end]() {
            float localBest = INF;
            for (int i = start; i < end; i++) {
                float thresh = nodeMin.load(memory_order_relaxed);
                float d = avxAligned(&lA[i], &lB[i], qA, qB, thresh);
                if (d < localBest) {
                    localBest = d;
                    float prev = nodeMin.load();
                    while (localBest < prev) if (nodeMin.compare_exchange_weak(prev, localBest)) break;
                }
            }
            });
    }
    for (auto& t : pool) t.join();

    float loc = nodeMin.load();
    float glob;
    MPI_Allreduce(&loc, &glob, 1, MPI_FLOAT, MPI_MIN, MPI_COMM_WORLD);
    double t2 = MPI_Wtime();

    if (rank == 0) printStats("MPI_MPI_Mem_AllR", t2 - t1, glob, 0.97);
    freeAligned(qA); freeAligned(qB);
    MPI_Finalize();
}