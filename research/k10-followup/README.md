# K10 follow-up

Compare unmodified upstream, existing candidate A, and independent finite-input candidate B. B uses scalar real-axis evaluation, signed imaginary-axis branch cuts, a near-zero linear approximation, an asymptotic large-magnitude formula and a rationalized distance identity in the middle. No external source code copied; not a complete IEEE special-value implementation. No performance or acceptance claim until evidence reviewed.

Grid: 436 cases per floating type per function, including signed zeros, subnormals, near branch points, large magnitudes. Compare native asinh/asin/acos against std::complex; finite-input numerical and sign failures reported separately. Some acos failures can be independent of asinh. Diagnostic results are not automatic promotion gates. Benchmark each actual native build on same runner, 9 samples per workload and variant, 2 warmups; 2 alternating rounds. Benchmark branch workload measures throughput but baseline answers can be wrong; compare correctness separately.

Downstream: KokkosKernels_ArithTraits.hpp complex specialization calls Kokkos::asin and acos (see kokkos/kokkos-kernels commit 136d084d0ef0cf4fbc2c895609cb8add5c3d2884 lines 334–335). Public API exposure is proven; application-level triggering frequency and material effect are not.
