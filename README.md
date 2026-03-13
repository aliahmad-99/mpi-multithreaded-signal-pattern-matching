# Parallel Signal Pattern Matching using MPI

This project implements a **parallel pattern recognition algorithm for 1D time-series signals** using multiple optimization strategies including:

- Multithreading
- Vectorization
- MPI (Message Passing Interface)
- Hybrid MPI + Multithreading

The project was developed for a **Parallel Computing course**.

---

# Problem Description

We are given a **large historical signal** consisting of two variables evolving in time:

α = (α1, α2, α3, ..., αn)  
β = (β1, β2, β3, ..., βn)

We also have a smaller **query signal**:

γ = (γ1, γ2, γ3, ..., γm)  
δ = (δ1, δ2, δ3, ..., δm)

The objective is to **find where the query signal best matches the historical signal**.

---

# Pattern Matching Algorithm

The query signal is **slid across the historical data**.  
For each offset we compute the **Sum of Absolute Differences (SAD)**.

Distance metric:

D = Σ |α_i − γ_i| + Σ |β_i − δ_i|

For each position:

1. Extract a segment from the historical signal
2. Compute the distance to the query signal
3. Store the minimum distance

The offset with the **lowest distance** corresponds to the **best matching pattern**.

---

# Why Parallelization

The historical signal can be very large, making the computation expensive.

However, **each offset computation is independent**, which makes the problem ideal for parallelization.

---

# Implementations

This project contains several implementations:

### SequentialVersion
Baseline implementation where the algorithm runs on a single thread.

---

### MultithreadingVersion
Uses CPU threads to compute multiple offsets simultaneously.

---

### VectorizationVersion
Uses SIMD/vector instructions to accelerate the distance calculations.

---

### MPI
Distributes the workload across multiple processes using **MPI (Message Passing Interface)**.

Each MPI process computes distances for a subset of offsets.

---

### MT_MPI
Hybrid implementation combining:

- MPI for distributed processing
- Multithreading within each process

---

### MT_MPIopt
Optimized hybrid MPI + multithreading implementation.

---

### MT_MPIoptext
Extended optimized version with additional performance improvements.

---

# Running the MPI Version

After building the MPI executable, run the program using:
mpiexec -n 4 mpi.exe

Where:

-n 4 launches **4 MPI processes** running in parallel.

Each process computes part of the search space and the results are combined to find the best match.

---

# Technologies Used

- C++
- MPI
- Multithreading
- Parallel Computing
- SIMD / Vectorization

---