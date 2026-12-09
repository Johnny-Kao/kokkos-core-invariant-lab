#include <Kokkos_Core.hpp>
#include <std_algorithms/Kokkos_Unique.hpp>
#include <std_algorithms/Kokkos_UniqueCopy.hpp>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <vector>
#include <random>
#include <cstdlib>
using Exec=Kokkos::OpenMP;
using Team=Kokkos::TeamPolicy<Exec>;
using Member=Team::member_type;
using Matrix=Kokkos::View<int**,Kokkos::LayoutRight,Exec>;
using Counts=Kokkos::View<int*,Exec>;

void test(int n,int team_size,int pattern) {
  const int rows=16;
  Matrix input("input",rows,n), seed("seed",rows,n), tmp("scratch",rows,n);
  Counts counts("counts",rows);
  auto h=Kokkos::create_mirror_view(seed);
  std::mt19937 rng(20261210);
  for(int r=0;r<rows;r++) for(int i=0;i<n;i++)
    h(r,i)=pattern==0?i:pattern==1?i/4:pattern==2?0:int(rng()%8);
  Kokkos::deep_copy(seed,h);
  std::vector<std::vector<int>> expected(rows);
  for(int r=0;r<rows;r++) {
    for(int i=0;i<n;i++) expected[r].push_back(h(r,i));
    expected[r].erase(std::unique(expected[r].begin(),expected[r].end()),expected[r].end());
  }
  for(int variant=0;variant<3;variant++) {
    std::vector<double> times;
    for(int rep=0;rep<9;rep++) {
      Kokkos::deep_copy(input,seed);
      Exec().fence();
      const auto t=std::chrono::steady_clock::now();
      Kokkos::parallel_for("unique-probe",Team(rows,team_size),KOKKOS_LAMBDA(const Member& team) {
        const int r=team.league_rank();
        auto row=Kokkos::subview(input,r,Kokkos::ALL());
        auto scratch=Kokkos::subview(tmp,r,Kokkos::ALL());
        auto first=Kokkos::Experimental::begin(row);
        int count=0;
        if(variant==0) {
          count=Kokkos::Experimental::unique(team,row)-first;
        } else if(variant==1) {
          // Diagnostic upper bound only: external, preallocated O(N) buffer.
          count=Kokkos::Experimental::unique_copy(team,row,scratch)-Kokkos::Experimental::begin(scratch);
          team.team_barrier();
          Kokkos::parallel_for(Kokkos::TeamThreadRange(team,count),[&](int i){row(i)=scratch(i);});
        } else {
          // No additional storage: parallel detect all-distinct, serial fallback.
          int duplicates=0;
          Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team,n>0?n-1:0),[&](int i,int& v){v+=row(i)==row(i+1);},duplicates);
          if(duplicates==0) count=n;
          else count=Kokkos::Experimental::unique(team,row)-first;
        }
        team.team_barrier();
        Kokkos::single(Kokkos::PerTeam(team),[&](){counts(r)=count;});
      });
      Exec().fence();
      double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();
      if(rep>=2)times.push_back(us);
      auto out=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},input);
      auto c=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},counts);
      for(int r=0;r<rows;r++){
        if(c(r)!=int(expected[r].size())) {std::cerr<<"BAD_COUNT "<<variant<<" "<<n<<" "<<team_size<<" "<<pattern<<"\n";std::abort();}
        for(int i=0;i<c(r);i++)if(out(r,i)!=expected[r][i]) {std::cerr<<"BAD_PREFIX "<<variant<<" "<<n<<" "<<team_size<<" "<<pattern<<"\n";std::abort();}
      }
    }
    std::sort(times.begin(),times.end());
    std::cout<<"F02 "<<n<<" "<<team_size<<" "<<pattern<<" "<<variant<<" "<<times[times.size()/2]<<"\n";
  }
}
int main(int argc,char**argv){
 Kokkos::initialize(argc,argv);
 for(int team:{1,2,4}) for(int n:{0,1,64,1024,16384,262144})
  for(int p=0;p<4;p++)test(n,team,p);
 Kokkos::finalize();
}
