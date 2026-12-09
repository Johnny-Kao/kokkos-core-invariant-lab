#include <Kokkos_Core.hpp>
template<class T> void instantiate() {
  using Z=Kokkos::complex<T>;
  Kokkos::View<Z*, Kokkos::Cuda> result("result", 2);
  Kokkos::parallel_for("asinh device compile", Kokkos::RangePolicy<Kokkos::Cuda>(0, 2),
    KOKKOS_LAMBDA(int i) {
      Z z(T(i)-T(1), T(0.25));
      result(i)=Kokkos::asinh(z)+Kokkos::asin(z);
    });
}
int main(int argc,char** argv) {
  Kokkos::initialize(argc,argv);
  instantiate<float>();
  instantiate<double>();
  Kokkos::finalize();
}
