#include <mpi.h>
#include <stdio.h>

#include "monte_carlo.h"
#include "util.h"

#ifdef _OPENMP
#include <omp.h>
#endif

double monte_carlo(double *xs, double *ys, int num_points, int mpi_rank, int mpi_world_size, int threads_per_process) {
  // TODO: Parallelize the code using mpi_world_size processes (one process per node).
  // In total, (mpi_world_size * threads_per_process) threads will collaborate to compute pi.
  
  // Broadcast data into all MPI processes
  MPI_Bcast(xs, num_points, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  MPI_Bcast(ys, num_points, MPI_DOUBLE, 0, MPI_COMM_WORLD);

  // Calculate the range of indices for the current MPI process
  const long int q = num_points / mpi_world_size;
  const long int r = num_points - q * mpi_world_size;

  const long int start_index = (q + 1) * mpi_rank + (mpi_rank >= r) * (r - mpi_rank);
  const long int end_index = (q + 1) * (mpi_rank + 1) + (mpi_rank >= r) * (r - mpi_rank - 1);

  // Initialize a counter for points inside the unit circle
  long int count = 0;

  // Use OpenMP to parallelize the loop for the Monte Carlo simulation
#pragma omp parallel for reduction(+:count) num_threads(threads_per_process)
  for (long int i = start_index; i < end_index; ++i) {
    const double x = xs[i];
    const double y = ys[i];
    count += (x * x + y * y <= 1.0);
  }

  // Sum the counts for all MPI processes
  long int sum = 0;
  MPI_Reduce(&count, &sum, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

  // Rank 0 should return the estimated PI value
  // Other processes can return any value (don't care)
  return (double) 4.0 * sum / num_points;
}
