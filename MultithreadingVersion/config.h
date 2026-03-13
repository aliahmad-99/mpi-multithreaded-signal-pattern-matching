#pragma once
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <cstdlib>

using namespace std;

// --- CONFIGURATION ---
int N = 1000000;   // History Size
const int M = 1000;      // Query Size
const float INF = 1e30f; // Infinity

// --- DATA GENERATION ---
void generateData(vector<float>& hA, vector<float>& hB, vector<float>& qA, vector<float>& qB) {
    hA.resize(N); hB.resize(N);
    qA.resize(M); qB.resize(M);
    srand(50);

    for (int i = 0; i < N; i++) {
        hA[i] = (float)(rand() % 100);
        hB[i] = (float)(rand() % 100);
    }
    int offset = N / 2;
    for (int i = 0; i < M; i++) {
        qA[i] = (float)(rand() % 100);
        qB[i] = (float)(rand() % 100);
    }   
}

// --- METRICS CALCULATION ---
// Added 'result' here to prevent Dead Code Elimination
void printStats(string name, double timeSec, float result, double seqTimeSec = 0.0) {
    double totalOps = (double)(N - M) * M * 6.0;
    double gflops = (totalOps / timeSec) / 1e9;
    double bytesProcessed = (double)N * 2 * sizeof(float);
    double bandwidth = (bytesProcessed / timeSec) / 1e9;

    cout << "------------------------------------------------" << endl;
    cout << "Implementation: " << name << endl;
    cout << "Result:         " << result << endl; // Printing result forces calculation
    cout << "Time:           " << timeSec * 1000.0 << " ms" << endl;
    cout << "Performance:    " << gflops << " GFLOPS" << endl;
    cout << "Bandwidth:      " << bandwidth << " GB/s" << endl;

    if (seqTimeSec > 0.0) {
        cout << "Speedup:        " << seqTimeSec / timeSec << "x" << endl;
    }
    cout << "------------------------------------------------" << endl;
}