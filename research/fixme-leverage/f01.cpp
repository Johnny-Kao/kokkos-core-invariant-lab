#include <Kokkos_Core.hpp>
#include <iostream>
#include <string>
#include <cstdlib>

template<class T, class Layout> long long exercise(int n) {
  using V1=Kokkos::View<T*, Layout>;
  using V2=Kokkos::View<T**, Layout>;
  using V3=Kokkos::View<T*[3], Layout>;
  using V4=Kokkos::View<T***, Layout>;
  V1 a("a",n); V2 b("b",n,n); V3 c("c",n,3); V4 d("d",n,n,n);
  using U1=Kokkos::View<T*, Layout,Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using U3=Kokkos::View<T*[3],Layout,Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  U1 ua(a.data(),n); U3 uc(c.data(),n,3);
  return a.size()+b.size()+c.size()+d.size()+ua.size()+uc.size();
}
template<class T> long long both(int n) {
  return exercise<T,Kokkos::LayoutLeft>(n)+exercise<T,Kokkos::LayoutRight>(n);
}
int main(int argc,char** argv) {
  Kokkos::initialize();
  if(argc>1 && std::string(argv[1])=="bad-rank") {
    Kokkos::View<double*[3]> a("bad",2,3,4);
    std::cout << a.size();
  } else if(argc>1 && std::string(argv[1])=="bad-static") {
    Kokkos::View<double*[3]> a("bad",2,4);
    std::cout << a.size();
  } else {
    int n=argc+2;
    auto total=both<int>(n)+both<unsigned>(n)+both<long>(n)+both<unsigned long>(n)+
      both<float>(n)+both<double>(n)+both<short>(n)+both<unsigned short>(n);
    auto expected=16LL*(2*n+n*n+6*n+n*n*n);
    std::cout<<"F01_CHECK actual="<<total<<" expected="<<expected<<"\n";
    if(total!=expected) std::abort();
  }
  Kokkos::finalize();
}
