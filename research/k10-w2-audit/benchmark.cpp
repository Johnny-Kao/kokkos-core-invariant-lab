#include <Kokkos_Core.hpp>
#include <Kokkos_Complex.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
#include <type_traits>
#include <random>

template<class T> bool close(T a,T b) {
  if(std::isnan(b)) return std::isnan(a);
  if(std::isinf(b)) return a==b;
  if(!std::isfinite(a)) return false;
  if(b==T(0)) return a==T(0) && std::signbit(a)==std::signbit(b);
  return std::abs(a-b)<=std::max(T(128)*std::numeric_limits<T>::epsilon()*std::abs(b),
                                T(2)*std::numeric_limits<T>::denorm_min());
}
template<class T> void correctness(bool boundary=false, bool stress=false) {
  using Z=Kokkos::complex<T>; using Exec=Kokkos::DefaultExecutionSpace;
  const T e=std::numeric_limits<T>::epsilon();
  const T huge=std::numeric_limits<T>::max()/T(4);
  const T tiny=e/T(8);
  const T den=std::numeric_limits<T>::denorm_min();
  const T large=std::is_same_v<T,float>?T(1e4):T(1e8);
  std::vector<std::complex<T>> in;
  const T axes[]={T(0),T(-0.0),den,-den,tiny,-tiny,T(0.25),T(-0.25),T(1)-e,T(-1)+e,T(1),T(-1),T(1)+e,T(-1)-e,T(2),T(-2),large,-large,huge,-huge};
  for(T x:axes) for(T y:axes) in.emplace_back(x,y);
  for(int j=0;j<12;++j) {
    T m=std::ldexp(T(1),std::numeric_limits<T>::min_exponent+
          (std::numeric_limits<T>::max_exponent-std::numeric_limits<T>::min_exponent-2)*j/11);
    in.emplace_back(m,m/T(2)); in.emplace_back(-m,m/T(2)); in.emplace_back(m,-m/T(2));
  }
  if(boundary) {
    in.clear();
    const T lo=T(0.125), hi=T(8), inf=std::numeric_limits<T>::infinity();
    const T points[]={std::nextafter(lo,T(0)),lo,std::nextafter(lo,inf),
        std::nextafter(hi,T(0)),hi,std::nextafter(hi,inf),T(0.25),T(1),T(2)};
    for(T x:points) for(T y:points) for(int sx:{-1,1}) for(int sy:{-1,1})
      in.emplace_back(T(sx)*x,T(sy)*y);
    // Sweep the additional triangular guard's a+b=8 boundary.
    for(int j=1;j<32;++j) {
      T x=T(j)/T(4), y=T(8)-x;
      for(T z:{std::nextafter(y,T(0)),y,std::nextafter(y,inf)})
        for(int sx:{-1,1}) for(int sy:{-1,1})
          in.emplace_back(T(sx)*x,T(sy)*z);
    }
    std::mt19937 rng(9821);
    std::uniform_real_distribution<T> mag(lo,hi);
    for(int k=0;k<4096;++k)
      in.emplace_back((k&1?-T(1):T(1))*mag(rng),(k&2?-T(1):T(1))*mag(rng));
  }
  if(stress) {
    in.clear();
    const T inf=std::numeric_limits<T>::infinity();
    std::vector<T> bounds;
    for(T x:{T(0.03125),T(0.0625),T(0.125),T(1),T(8),T(16),T(32)})
      for(T y:{std::nextafter(x,T(0)),x,std::nextafter(x,inf)})
        bounds.push_back(y);
    for(T a:bounds) for(T b:bounds)
      for(int sx:{-1,1}) for(int sy:{-1,1})
        in.emplace_back(T(sx)*a,T(sy)*b);
    std::mt19937 rng(20261210);
    std::uniform_real_distribution<T> expo(T(-8),T(8));
    std::uniform_real_distribution<T> fraction(T(0.5),T(1));
    std::uniform_int_distribution<int> expfull(std::numeric_limits<T>::min_exponent-std::numeric_limits<T>::digits,
                                               std::numeric_limits<T>::max_exponent-1);
    for(int k=0;k<8192;++k) {
      T a=std::exp2(expo(rng)), b=std::exp2(expo(rng));
      if(k%4==0) { a=std::ldexp(fraction(rng),expfull(rng)); b=T(1)+T(k%3-1)*e; }
      if(k%4==1) { a=std::ldexp(fraction(rng),expfull(rng)); b=std::ldexp(fraction(rng),expfull(rng)); }
      in.emplace_back((k&1?-a:a),(k&2?-b:b));
    }
  }
  Kokkos::View<Z*,typename Exec::memory_space> input("input",in.size());
  Kokkos::View<Z**,typename Exec::memory_space> output("output",in.size(),3);
  auto h=Kokkos::create_mirror_view(input);
  for(size_t k=0;k<in.size();++k) h(k)=Z(in[k].real(),in[k].imag());
  Kokkos::deep_copy(input,h);
  Kokkos::parallel_for("asinh and dependents",Kokkos::RangePolicy<Exec>(0,in.size()),KOKKOS_LAMBDA(int k){
    output(k,0)=Kokkos::asinh(input(k));
    output(k,1)=Kokkos::asin(input(k));
    output(k,2)=Kokkos::acos(input(k));
  });
  auto got=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},output);
  const char* names[]={"asinh","asin","acos"};
  const char* type=std::is_same_v<T,float>?"float":"double";
  for(int f=0;f<3;++f){
    int fail=0,nonfinite=0,sign=0;
    for(size_t k=0;k<in.size();++k){
      auto w=f==0?std::asinh(in[k]):f==1?std::asin(in[k]):std::acos(in[k]);
      const auto g=got(k,f);
      if(close(g.real(),w.real())&&close(g.imag(),w.imag())) continue;
      ++fail;
      if((std::isfinite(w.real())&&!std::isfinite(g.real()))||(std::isfinite(w.imag())&&!std::isfinite(g.imag()))) ++nonfinite;
      if((w.real()!=0&&g.real()!=0&&std::signbit(w.real())!=std::signbit(g.real()))||
         (w.imag()!=0&&g.imag()!=0&&std::signbit(w.imag())!=std::signbit(g.imag()))) ++sign;
      std::cout<<"FAIL "<<type<<" "<<names[f]<<" case="<<k<<" input="<<in[k]<<" got=("<<g.real()<<","<<g.imag()<<") expected="<<w<<"\n";
    }
    std::cout<<"CORRECT "<<type<<" "<<names[f]<<" cases="<<in.size()<<" fail="<<fail<<" nonfinite="<<nonfinite<<" sign="<<sign<<"\n";
  }
}
template<class T> void benchmark(const std::string& mode) {
  using Z=Kokkos::complex<T>; using Exec=Kokkos::DefaultExecutionSpace;
  constexpr int n=1<<19;
  Kokkos::View<Z*,typename Exec::memory_space> input("benchmark",n);
  auto h=Kokkos::create_mirror_view(input);
  std::mt19937 selector(20261210);
  int fallback_percent=mode=="fallback01"?1:mode=="fallback10"?10:mode=="fallback50"?50:mode=="fallback100"?100:0;
  for(int k=0;k<n;++k) {
    T a=T(0.25)+T((k*17)%1024)/T(256), b=T(0.25)+T((k*31)%512)/T(256);
    if(k&1) a=-a; if(k&2) b=-b;
    if(mode=="real") b=T(0);
    else if(mode=="mixed" && (k%8==0)) b=T(0);
    else if(mode=="branch") { a=(k&1)?T(-0.0):T(0); b=(k&2)?T(-2):T(2); }
    if(fallback_percent && int(selector()%100)<fallback_percent) {
      // Moderate, finite inputs outside both guards; no overflow in baseline.
      if(k&1) a=std::copysign(T(0.0625),a);
      else b=std::copysign(T(12),b);
    }
    if(mode=="truefallback") { if(k&1) a=std::copysign(T(0.015625),a); else b=std::copysign(T(64),b); }
    if(mode=="wide") { a*=T(4); b*=T(4); }
    if(mode=="nearaxis") a=std::copysign(T(0.03125)+T(k%128)/T(1024),a);
    h(k)=Z(a,b);
  }
  Kokkos::deep_copy(input,h);
  T checksum{};
  auto run=[&](){
    T sum{};
    Kokkos::fence();
    auto start=std::chrono::steady_clock::now();
    Kokkos::parallel_reduce("asinh throughput",Kokkos::RangePolicy<Exec>(0,n),KOKKOS_LAMBDA(int k,T& acc){
      auto v=Kokkos::asinh(input(k)); acc+=Kokkos::fabs(v.real())+Kokkos::fabs(v.imag());
    },sum);
    Kokkos::fence();
    auto finish=std::chrono::steady_clock::now();
    checksum=sum;
    return std::chrono::duration<double,std::nano>(finish-start).count()/n;
  };
  run();run();
  std::vector<double> times; for(int i=0;i<9;++i) times.push_back(run());
  std::sort(times.begin(),times.end());
  std::cout<<"BENCH "<<(std::is_same_v<T,float>?"float":"double")<<" "<<mode<<" ns="<<times[4]<<" min="<<times.front()<<" max="<<times.back()<<" checksum="<<checksum<<"\n";
}
int main(int argc,char** argv){
  Kokkos::initialize();
  std::cout<<std::setprecision(17);
  if(argc==2 && std::string(argv[1])=="correct") {correctness<float>();correctness<double>();}
  else if(argc==2 && std::string(argv[1])=="boundary") {correctness<float>(true);correctness<double>(true);}
  else if(argc==2 && std::string(argv[1])=="stress") {correctness<float>(false,true);correctness<double>(false,true);}
  else if(argc==2 && std::string(argv[1])=="bench") {
    for(auto mode:{"complex","real","mixed","wide","nearaxis","truefallback"}){benchmark<float>(mode);benchmark<double>(mode);}
  } else { Kokkos::finalize(); return 2; }
  Kokkos::finalize();
}
