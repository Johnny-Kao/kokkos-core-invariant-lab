#include <Kokkos_Core.hpp>
#include <Kokkos_Complex.hpp>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

template<class T> struct Case {
  const char* name;
  T re, im;
  // 0 = ordinary control; 1 = candidate target; 2 = exploratory residual.
  int group;
};

template<class T> bool close(T actual, T expected) {
  if (std::isnan(expected)) return std::isnan(actual);
  if (std::isinf(expected)) return actual == expected;
  if (!std::isfinite(actual)) return false;
  if (expected == T(0)) return actual == T(0) &&
      std::signbit(actual) == std::signbit(expected);
  return std::abs(actual - expected) <=
      T(128)*std::numeric_limits<T>::epsilon()*std::abs(expected);
}

struct Result { int control_fail = 0, target_fail = 0, residual_fail = 0; bool cancellation_reproduced = false; };

template<class T> Result probe() {
  using Z = Kokkos::complex<T>;
  using Exec = Kokkos::DefaultExecutionSpace;
  const T large = std::is_same_v<T,float> ? T(1e4) : T(1e8);
  const T huge = std::numeric_limits<T>::max()/T(4);
  const T tiny = std::numeric_limits<T>::epsilon()/T(8);
  const std::vector<Case<T>> cases{
    {"ordinary_first_quadrant",T(2),T(0.75),0},
    {"ordinary_fourth_quadrant",T(0.5),T(-0.25),0},
    {"negative_real_cancellation",-large,T(0),1},
    {"negative_real_moderate",-large/T(100),T(0),1},
    {"negative_complex_upper",-large,T(1),1},
    {"negative_complex_lower",-large,T(-1),1},
    {"tiny_real_positive",tiny,T(0),1},
    {"tiny_real_negative",-tiny,T(-0.0),1},
    {"huge_positive_real",huge,T(0),1},
    {"huge_negative_real",-huge,T(-0.0),1},
    {"negative_ordinary",T(-2),T(0.75),1},
    {"pure_imaginary_branch_upper",T(0),T(2),2},
    {"pure_imaginary_branch_lower",T(0),T(-2),2},
    {"negative_zero_real_branch",T(-0.0),T(2),2},
    {"huge_nonreal",huge,huge,2},
    {"tiny_nonreal",tiny,tiny,2},
  };
  Kokkos::View<Z*, typename Exec::memory_space> input("input",cases.size()), output("output",cases.size());
  auto h = Kokkos::create_mirror_view(input);
  for (size_t k=0;k<cases.size();++k) h(k)=Z(cases[k].re,cases[k].im);
  Kokkos::deep_copy(input,h);
  Kokkos::parallel_for("complex_asinh",Kokkos::RangePolicy<Exec>(0,cases.size()),
    KOKKOS_LAMBDA(const int k) {output(k)=Kokkos::asinh(input(k));});
  auto got=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},output);
  Result result;
  for (size_t k=0;k<cases.size();++k) {
    auto c=cases[k];
    auto want=std::asinh(std::complex<T>(c.re,c.im));
    bool ok=close(got(k).real(),want.real())&&close(got(k).imag(),want.imag());
    std::cout<< (std::is_same_v<T,float>?"float":"double")<<" group="<<c.group<<" "<<c.name
       <<" "<<(ok?"PASS":"FAIL")<<" got=("<<got(k).real()<<","<<got(k).imag()
       <<") ref=("<<want.real()<<","<<want.imag()<<")\n";
    if (!ok) {
      if(c.group==0) ++result.control_fail;
      else if(c.group==1) ++result.target_fail;
      else ++result.residual_fail;
      if(std::string(c.name)=="negative_real_cancellation") result.cancellation_reproduced=true;
    }
  }
  return result;
}

int main(int argc,char** argv) {
  const bool baseline=argc==2 && std::string(argv[1])=="baseline";
  if(argc!=2 || (!baseline && std::string(argv[1])!="candidate")) return 2;
  Kokkos::initialize();
  std::cout<<std::setprecision(17)<<"backend="<<Kokkos::DefaultExecutionSpace::name()<<"\n";
  auto f=probe<float>(); auto d=probe<double>();
  Kokkos::finalize();
  std::cout<<"controls_failed="<<f.control_fail+d.control_fail
      <<" targets_failed="<<f.target_fail+d.target_fail
      <<" residuals_failed="<<f.residual_fail+d.residual_fail<<"\n";
  if(f.control_fail+d.control_fail) return 1;
  if(baseline) {
    if(!f.cancellation_reproduced || !d.cancellation_reproduced) return 1;
    std::cout<<"EXPECTED_RED_CONFIRMED\n";
  } else {
    if(f.target_fail+d.target_fail) return 1;
    std::cout<<"TARGETED_GREEN_CONFIRMED\n";
  }
  return 0;
}
