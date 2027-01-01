# EPYC Milan whole-call checks

These experiments measure the kernels in this repository. Each JSON manifest pins every source file by SHA-256 and identifies the control first on each board. The additional null library is an exact copy of the compiled control. Historical reference entries are timing comparisons and may have known numerical or rules issues. Only independently tested candidates are eligible for further review.

The manual calibrate workflow runs the milan path on a detected EPYC 7xx3, pins a single CPU, and keeps the original compare.c and multi.c timers separate. The paired timer alternates order, rotates through aligned placements and records thread CPU and wall throughput. The block timer shuffles order and uses process CPU and wall time. Both include the complete function call. General ratios use an equal-weight geometric mean across all twelve shapes. Results retain each launch, order, seed, raw observations, compiler, page policy, source hashes and twin. A successful GitHub status with no matching CPU yields no measurements.

Each current candidate gets a guard-page call with read-only inputs and an independent binary64 scale check. Full validation also runs separately. These experiments estimate the relative speed on an Azure VM. The competition judge has its own machine and final checks.

All published AutoPrize kernels are MIT-licensed by their respective authors. Original notices stay in source. Manifest entries with numeric IDs link to https://autoprize.org/api/submission?id=ID by replacing ID with the recorded number. New kernels, accompanying verification tools and measurements are from Terry-Ding and contributors.
