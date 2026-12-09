#include <Kokkos_Core.hpp>
#include <Kokkos_Complex.hpp>
#include <algorithm>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

template<class T> void audit() {
  using Z=Kokkos::complex<T>; using Exec=Kokkos::DefaultExecutionSpace;
  using L=long double;
  const T lo=T(1)/T(32), hi=T(32), e=std::numeric_limits<T>::epsilon();
  const T inf=std::numeric_limits<T>::infinity(), nan=std::numeric_limits<T>::quiet_NaN();
  const char* ty=std::is_same_v<T,float>?"float":"double";
  std::vector<std::complex<T>> in;
  // All samples here are in the closed W2 fast-path rectangle.
  std::vector<T> grid;
  for(int i=0;i<=256;++i) grid.push_back(std::exp2(T(-5)+T(10)*T(i)/T(256)));
  for(T x:grid) for(T y:grid) in.emplace_back(x,y);
  std::mt19937 rng(20261210);
  std::uniform_real_distribution<T> expo(T(-5),T(5));
  for(int k=0;k<131072;++k) {
    T a=std::exp2(expo(rng)), b=std::exp2(expo(rng));
    if(k%4==0) b=T(1)+T(k%3-1)*e;
    in.emplace_back(k&1?-a:a,k&2?-b:b);
  }
  const size_t fast_count=in.size();
  const T points[]={T(0),T(-0.0),T(1),T(-1),T(2),T(-2),inf,-inf,nan};
  for(T a:points) for(T b:points)
    if(!std::isfinite(a)||!std::isfinite(b)) in.emplace_back(a,b);
  const size_t special_end=in.size();
  // Isolate acos subtraction using even a reference-quality asin.
  for(T a:{T(2),T(4),T(16)}) for(T b:{e,e*e,std::numeric_limits<T>::min()})
    in.emplace_back(a,b);
  Kokkos::View<Z*,typename Exec::memory_space> input("input",in.size());
  Kokkos::View<Z**,typename Exec::memory_space> out("out",in.size(),3);
  auto h=Kokkos::create_mirror_view(input);
  for(size_t i=0;i<in.size();++i) h(i)=Z(in[i].real(),in[i].imag());
  Kokkos::deep_copy(input,h);
  Kokkos::parallel_for("audit",Kokkos::RangePolicy<Exec>(0,in.size()),KOKKOS_LAMBDA(int i){
    out(i,0)=Kokkos::asinh(input(i));out(i,1)=Kokkos::asin(input(i));out(i,2)=Kokkos::acos(input(i));
  });
  auto g=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},out);
  const char* names[]={"asinh","asin","acos"};
  auto cls=[](T x){return std::isnan(x)?'N':std::isinf(x)?(std::signbit(x)?'I':'i'):x==T(0)?(std::signbit(x)?'Z':'z'):(std::signbit(x)?'F':'f');};
  for(int f=0;f<3;++f) {
    L maxeps=0; size_t maxindex=0;
    int over8=0,over16=0,over32=0,over64=0,over128=0;
    for(size_t i=0;i<fast_count;++i) {
      std::complex<L> z(in[i].real(),in[i].imag());
      auto r=f==0?std::asinh(z):f==1?std::asin(z):std::acos(z);
      auto err=[&](T a,L b){return !std::isfinite(a)?std::numeric_limits<L>::infinity():std::abs(L(a)-b)/std::max(std::abs(b),L(std::numeric_limits<T>::min()))/L(e);};
      L worst=std::max(err(g(i,f).real(),r.real()),err(g(i,f).imag(),r.imag()));
      if(worst>maxeps){maxeps=worst;maxindex=i;}
      over8+=worst>8;over16+=worst>16;over32+=worst>32;over64+=worst>64;over128+=worst>128;
    }
    std::cout<<"ACCURACY "<<ty<<" "<<names[f]<<" n="<<fast_count<<" max_eps="<<maxeps<<" over8="<<over8<<" over16="<<over16<<" over32="<<over32<<" over64="<<over64<<" over128="<<over128<<" worst_input="<<in[maxindex]<<"\n";
    int mismatch=0;
    for(size_t i=fast_count;i<special_end;++i) {
      auto r=f==0?std::asinh(in[i]):f==1?std::asin(in[i]):std::acos(in[i]);
      auto actual=g(i,f);
      bool same=cls(actual.real())==cls(r.real())&&cls(actual.imag())==cls(r.imag());
      mismatch+=!same;
      std::cout<<"SPECIAL "<<ty<<" "<<names[f]<<" "<<i-fast_count<<" "<<cls(actual.real())<<cls(actual.imag())<<" ref="<<cls(r.real())<<cls(r.imag())<<" actual="<<actual.real()<<","<<actual.imag()<<" expected="<<r<<"\n";
    }
    std::cout<<"SPECIAL_SUMMARY "<<ty<<" "<<names[f]<<" cases="<<special_end-fast_count<<" class_mismatch="<<mismatch<<"\n";
  }
  for(size_t i=special_end;i<in.size();++i) {
    auto z=in[i], sa=std::asin(z), ca=std::acos(z);
    auto sub=std::acos(T(0))-sa.real();
    std::cout<<"ACOS_ISOLATION "<<ty<<" input="<<z<<" reference="<<ca.real()<<" subtraction_with_std_asin="<<sub<<" kokkos="<<g(i,2).real()<<"\n";
  }
}
int main(){Kokkos::initialize();std::cout<<std::setprecision(20);audit<float>();audit<double>();Kokkos::finalize();}
