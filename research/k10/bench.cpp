#include <Kokkos_Core.hpp>
#include <Kokkos_Complex.hpp>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <type_traits>
template<class T> void bench(const std::string& kind) {
  using Z=Kokkos::complex<T>;
  using Exec=Kokkos::DefaultExecutionSpace;
  constexpr int n=262144;
  Kokkos::View<Z*,typename Exec::memory_space> in("in",n),out("out",n);
  const int mode=kind=="positive"?0:kind=="negative"?1:kind=="mixed"?2:3;
  Kokkos::parallel_for("init",Kokkos::RangePolicy<Exec>(0,n),KOKKOS_LAMBDA(int i) {
    T r=T(0.125)+T(i%1021)/T(256), im=T(0.25)+T(i%1013)/T(512);
    if(mode==1 || (mode==2 && i%2)) r=-r;
    if(i%3==0) im=-im;
    if(mode==3) {im=T(0); if(i%2) r=-r;}
    in(i)=Z(r,im);
  });
  auto launch=[&](){
    Kokkos::parallel_for("asinh",Kokkos::RangePolicy<Exec>(0,n),KOKKOS_LAMBDA(int i){out(i)=Kokkos::asinh(in(i));});
    Exec().fence();
  };
  for(int i=0;i<4;++i) launch();
  Kokkos::Timer timer;
  for(int i=0;i<24;++i) launch();
  double ns=timer.seconds()*1e9/(24.0*n);
  double checksum=0;
  Kokkos::parallel_reduce("checksum",Kokkos::RangePolicy<Exec>(0,n),KOKKOS_LAMBDA(int i,double& s){s+=double(out(i).real())+double(out(i).imag());},checksum);
  if(!std::isfinite(checksum)||!std::isfinite(ns)||ns<=0) std::abort();
  std::cout<<"BENCH "<<(std::is_same_v<T,float>?"float":"double")<<" "<<kind<<" "<<std::setprecision(12)<<ns<<" "<<checksum<<"\n";
}
int main(int argc,char** argv) {
  if(argc!=2) return 2;
  Kokkos::initialize();
  {std::string k=argv[1]; bench<float>(k);bench<double>(k);}
  Kokkos::finalize();
}
