#include "config.h"
#include <mpi.h>

float solve(const vector<float>& A, const vector<float>& B, const vector<float>& qA, const vector<float>& qB, bool opt) {
    float m = INF;
    int n = A.size();
    for (int i = 0; i <= n - M; i++) {
        float d = 0;
        for (int j = 0; j < M; j++) {
            d += abs(A[i + j] - qA[j]) + abs(B[i + j] - qB[j]);
            if (opt && d >= m) break;
        }
        if (d < m) m = d;
    }
    return m;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    if (argc > 1) N = atoi(argv[1]);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    vector<float> hA, hB, qA, qB, lA, lB;
    if (rank == 0) generateData(hA, hB, qA, qB);

    int chunk = N / size;
    lA.resize(chunk + M); lB.resize(chunk + M); qA.resize(M); qB.resize(M);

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
    MPI_Bcast(qA.data(), M, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(qB.data(), M, MPI_FLOAT, 0, MPI_COMM_WORLD);

    double t1 = MPI_Wtime();
    float loc = solve(lA, lB, qA, qB, false);
    float gl;
    MPI_Reduce(&loc, &gl, 1, MPI_FLOAT, MPI_MIN, 0, MPI_COMM_WORLD);
    double t2 = MPI_Wtime();
    if (rank == 0) printStats("MPI Naive", t2 - t1, gl, 0.97);

    t1 = MPI_Wtime();
    loc = solve(lA, lB, qA, qB, true);
    MPI_Reduce(&loc, &gl, 1, MPI_FLOAT, MPI_MIN, 0, MPI_COMM_WORLD);
    t2 = MPI_Wtime();
    if (rank == 0) printStats("MPI Optimized", t2 - t1, gl, 0.97);

    MPI_Finalize();
}