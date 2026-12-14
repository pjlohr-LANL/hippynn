# ML-IAP hardware benchmark results

December 13–14, 2026. The fork at `f59c29e` was compared with LANL development at `f79986e`.

The comparison checks passed for 48/48 variants on each GPU and 40/48 on CPU. The 48,000-atom plain CPU setting failed during warmup for both revisions and both kernel selections. LAMMPS requested 172,668,910,720 bytes (about 161 GiB) for `MLIAPData:lmp_firstneigh` on a node with about 125 GiB of configured memory. The 48,000-atom CPU KOKKOS setting passed with both kernel selections.

Each setting uses the same seeded two-layer model, periodic structure, float32 precision, and LAMMPS library for both revisions. The runner starts one process with one MPI rank per variant and sets OpenMP to one thread. It runs upstream first, then the fork with 0, 1, and 3 outputs. Each table value is the median of five blocks of 100 NVE steps after 20 warmup steps. The timing includes computing and storing per-atom outputs. The runs used no callbacks or output files during timing.

All platforms used LAMMPS 20260212. The GPUs used the local LAMMPS builds with host-staged ML-IAP communication. These runs measure single-rank costs. For example, at 48,000 atoms with KOKKOS and automatic kernel selection, the fork with zero outputs took about 5% less time than upstream on both GPUs. Ratios varied across the other settings.

`Fork 0 / upstream` and `Fork 3 / fork 0` are elapsed-time ratios. A ratio below 1 means the numerator took less time. The [timing CSV](benchmark-timings.csv) includes the minimum and maximum block time and synchronization counts for each comparable variant.

| Kernel | LAMMPS | Atoms | Upstream ms/step | Fork 0 ms/step | Fork 1 ms/step | Fork 3 ms/step | Fork 0 / upstream | Fork 3 / fork 0 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pytorch (pytorch) | plain | 120 | 6.015 | 5.960 | 6.315 | 6.445 | 0.991 | 1.081 |
| pytorch (pytorch) | plain | 6,000 | 14.085 | 14.014 | 14.411 | 14.380 | 0.995 | 1.026 |
| pytorch (pytorch) | plain | 48,000 | 131.792 | 127.908 | 126.982 | 126.385 | 0.971 | 0.988 |
| pytorch (pytorch) | kokkos | 120 | 6.705 | 6.706 | 7.082 | 7.060 | 1.000 | 1.053 |
| pytorch (pytorch) | kokkos | 6,000 | 7.138 | 7.090 | 7.460 | 7.561 | 0.993 | 1.067 |
| pytorch (pytorch) | kokkos | 48,000 | 14.787 | 14.290 | 14.403 | 14.371 | 0.966 | 1.006 |
| auto (triton) | plain | 120 | 6.890 | 6.731 | 7.087 | 7.086 | 0.977 | 1.053 |
| auto (triton) | plain | 6,000 | 13.811 | 13.668 | 14.080 | 14.080 | 0.990 | 1.030 |
| auto (triton) | plain | 48,000 | 125.776 | 123.643 | 124.093 | 124.248 | 0.983 | 1.005 |
| auto (triton) | kokkos | 120 | 7.496 | 7.429 | 7.752 | 7.877 | 0.991 | 1.060 |
| auto (triton) | kokkos | 6,000 | 8.243 | 8.093 | 8.485 | 8.536 | 0.982 | 1.055 |
| auto (triton) | kokkos | 48,000 | 14.456 | 13.679 | 13.825 | 14.008 | 0.946 | 1.024 |

## AMD Instinct MI250

PyTorch 2.10.0+rocm7.1, Slurm job 17452201.


| Kernel | LAMMPS | Atoms | Upstream ms/step | Fork 0 ms/step | Fork 1 ms/step | Fork 3 ms/step | Fork 0 / upstream | Fork 3 / fork 0 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pytorch (pytorch) | plain | 120 | 6.073 | 6.645 | 6.377 | 7.083 | 1.094 | 1.066 |
| pytorch (pytorch) | plain | 6,000 | 19.597 | 19.548 | 19.992 | 19.844 | 0.998 | 1.015 |
| pytorch (pytorch) | plain | 48,000 | 137.244 | 158.542 | 145.046 | 141.363 | 1.155 | 0.892 |
| pytorch (pytorch) | kokkos | 120 | 7.627 | 7.772 | 8.064 | 7.139 | 1.019 | 0.918 |
| pytorch (pytorch) | kokkos | 6,000 | 9.311 | 9.722 | 10.161 | 9.888 | 1.044 | 1.017 |
| pytorch (pytorch) | kokkos | 48,000 | 39.264 | 38.668 | 38.645 | 38.996 | 0.985 | 1.008 |
| auto (triton) | plain | 120 | 6.873 | 7.622 | 8.004 | 7.794 | 1.109 | 1.023 |
| auto (triton) | plain | 6,000 | 16.802 | 13.391 | 16.842 | 16.791 | 0.797 | 1.254 |
| auto (triton) | plain | 48,000 | 108.215 | 108.507 | 108.143 | 107.476 | 1.003 | 0.991 |
| auto (triton) | kokkos | 120 | 8.632 | 8.104 | 9.024 | 9.025 | 0.939 | 1.114 |
| auto (triton) | kokkos | 6,000 | 9.124 | 9.081 | 9.371 | 9.387 | 0.995 | 1.034 |
| auto (triton) | kokkos | 48,000 | 15.050 | 14.334 | 14.742 | 14.682 | 0.952 | 1.024 |

## Intel Xeon Max 9480

PyTorch 2.10.0+cu128 with the CPU device, Slurm job 17452202.


| Kernel | LAMMPS | Atoms | Upstream ms/step | Fork 0 ms/step | Fork 1 ms/step | Fork 3 ms/step | Fork 0 / upstream | Fork 3 / fork 0 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pytorch (pytorch) | plain | 120 | 3.626 | 5.735 | 5.677 | 5.777 | 1.581 | 1.007 |
| pytorch (pytorch) | plain | 6,000 | 70.744 | 71.181 | 71.449 | 71.462 | 1.006 | 1.004 |
| pytorch (pytorch) | kokkos | 120 | 4.388 | 4.525 | 4.549 | 4.605 | 1.031 | 1.018 |
| pytorch (pytorch) | kokkos | 6,000 | 44.924 | 44.793 | 45.803 | 45.112 | 0.997 | 1.007 |
| pytorch (pytorch) | kokkos | 48,000 | 347.680 | 350.921 | 350.559 | 348.202 | 1.009 | 0.992 |
| auto (numba) | plain | 120 | 5.486 | 5.491 | 5.554 | 5.626 | 1.001 | 1.025 |
| auto (numba) | plain | 6,000 | 58.516 | 58.356 | 59.839 | 60.234 | 0.997 | 1.032 |
| auto (numba) | kokkos | 120 | 4.749 | 4.716 | 4.872 | 4.861 | 0.993 | 1.031 |
| auto (numba) | kokkos | 6,000 | 38.835 | 39.088 | 39.681 | 39.783 | 1.007 | 1.018 |
| auto (numba) | kokkos | 48,000 | 267.980 | 267.830 | 270.837 | 272.029 | 0.999 | 1.016 |
