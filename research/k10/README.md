# K10: complex asinh numerical correctness

Pinned upstream: 839e636eee6ba3b8cf03d9107cce4eccf0bed9d9.

Candidate A is an isolated, independently derived change: use scalar asinh on the real axis and reflect negative real components using odd symmetry. It is not intended as a comprehensive complex elementary-function implementation. Nonreal extreme magnitudes, branch cuts and very small complex values are diagnostic cases, not acceptance targets. No claim of GPU compatibility or production prevalence is made.

Native public Kokkos API: float and double, actual parallel_for on Serial and OpenMP, std::complex oracle. RED jobs require the named cancellation case to fail for both types while ordinary controls pass. GREEN jobs require all targeted cases and controls to pass; residuals are logged and not considered solved. All compilation/execution is in GitHub Actions. No upstream change or PR.
