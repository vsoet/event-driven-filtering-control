#include "hotloop.hpp"
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <limits>

using Clock=std::chrono::steady_clock;
using hot::Kernel;
using hot::Trial;

// Ratio measures include the clock reads. No outliers are discarded.
double micros(Clock::time_point a,Clock::time_point b){
  return std::chrono::duration<double,std::micro>(b-a).count();
}
void lat(std::ostream& os,std::vector<double>& values) {
  std::sort(values.begin(),values.end());
  const auto misses=values.end()-std::upper_bound(values.begin(),values.end(),15.);
  os<<"{\"count\":"<<values.size()<<",\"p50_us\":"<<hot::quantile(values,.5)
    <<",\"p95_us\":"<<hot::quantile(values,.95)<<",\"p99_us\":"<<hot::quantile(values,.99)
    <<",\"max_us\":"<<values.back()<<",\"over_15us\":"<<misses
    <<",\"target_all_under_or_equal_15us\":"<<(misses?"false":"true")<<"}";
}
void iters(std::ostream& os,std::vector<double>& v){
  std::sort(v.begin(),v.end());
  os<<"{\"count\":"<<v.size()<<",\"p50\":"<<hot::quantile(v,.50)
    <<",\"p95\":"<<hot::quantile(v,.95)<<",\"p99\":"<<hot::quantile(v,.99)
    <<",\"max\":"<<(v.empty()?0.:v.back())<<"}";
}
bool all_good(const Trial& out) {
  return std::abs(out.action)<=hot::bound && std::isfinite(out.action) && out.success;
}

std::string audit(int nx,int horizon,std::size_t ns){
  Kernel model(nx,horizon,ns+hot::warmups);
  const std::size_t validation=std::min<std::size_t>(ns,1000);
  double maxkkt=0.,maxcov=0.;
  for(std::size_t i=0;i<hot::warmups+validation;++i){
    Trial r;
    {const hot::NoMalloc guard; r=model.step(i);}
    if (!all_good(r)) throw std::runtime_error("fixture failed validation before timing");
    if(i>=hot::warmups){
      maxkkt=std::max(maxkkt,model.explicit_kkt());
      if (i%11==0){
        const hot::M decomp=model.cov.llt().matrixL();
        maxcov=std::max(maxcov,(model.cov-decomp*decomp.transpose()).cwiseAbs().maxCoeff());
      }
    }
  }
  if(!(maxkkt<5e-6) || !(maxcov<1e-11)) throw std::runtime_error("initial KKT or covariance audit failed");

  std::vector<double> filter(ns),qp(ns),total(ns),calm,jump;
  calm.reserve(ns); jump.reserve(ns);
  double sum=0.,maxpr=0.,maxdual=0.,sumabs=0.;
  std::size_t fail=0,violate=0,calm_active=0,jump_active=0;
  std::uint64_t iterations=0;
  model.reset();
  {
    const hot::NoMalloc guard;
    for(std::size_t i=0;i<hot::warmups;++i) model.step(i);
    for(std::size_t j=0;j<ns;++j){
      const std::size_t i=j+hot::warmups;
      const auto start=Clock::now();
      const Trial out=model.step(i);
      const auto end=Clock::now();
      total[j]=micros(start,end);
      sum+=(1.+double(j%19))*out.action;
      sumabs+=std::abs(out.action);
      iterations+=out.iterations;
      maxpr=std::max(maxpr,out.primal);maxdual=std::max(maxdual,out.dual);
      fail+=!out.success;
      violate+=(std::abs(out.action)>hot::bound || !std::isfinite(out.action));
      const bool active = model.split.cwiseAbs().maxCoeff() >= hot::bound-1e-10;
      if(model.events[i].burst) {jump.push_back(out.iterations); jump_active+=active;}
      else {calm.push_back(out.iterations); calm_active+=active;}
    }
  }
  model.reset();
  double sum2=0.;
  {
    const hot::NoMalloc guard;
    for(std::size_t i=0;i<hot::warmups;++i) model.step(i);
    for(std::size_t j=0;j<ns;++j){
      const std::size_t i=j+hot::warmups;
      const auto a=Clock::now();
      model.filtering(i);
      const auto b=Clock::now();
      const Trial out=model.optimization();
      const auto c=Clock::now();
      filter[j]=micros(a,b);
      qp[j]=micros(b,c);
      sum2+=(1.+double(j%19))*out.action;
    }
  }
  if(sum!=sum2) throw std::runtime_error("timed replays disagree");
  std::ostringstream out;
  out<<std::setprecision(16)<<"{\"state_dimension\":"<<nx
     <<",\"horizon\":"<<horizon<<",\"validation_events\":"<<validation
     <<",\"max_reference_kkt\":"<<maxkkt<<",\"max_covariance_cholesky_error\":"<<maxcov
     <<",\"action_checksum\":"<<sum<<",\"sum_absolute_action\":"<<sumabs
     <<",\"iteration_checksum\":"<<iterations<<",\"iteration_limit_failures\":"<<fail
     <<",\"calm_events_with_active_qp_bound\":"<<calm_active
     <<",\"jump_events_with_active_qp_bound\":"<<jump_active
     <<",\"applied_bound_violations\":"<<violate<<",\"max_primal_residual\":"<<maxpr
     <<",\"max_dual_residual\":"<<maxdual<<",\"filter\":";lat(out,filter);
  out<<",\"qp\":";lat(out,qp);
  out<<",\"event_to_action\":";lat(out,total);
  out<<",\"calm_iterations\":";iters(out,calm);
  out<<",\"jump_iterations\":";iters(out,jump);
  out<<"}";
  return out.str();
}
int main(int argc,char** argv){
  try{
    const std::size_t count=argc>1?std::stoull(argv[1]):100000;
    if(count<10 || count>1'000'000) throw std::invalid_argument("need 10..1000000 measured events");
    std::cout<<"{\"eigen\":\""<<EIGEN_WORLD_VERSION<<'.'<<EIGEN_MAJOR_VERSION<<'.'<<EIGEN_MINOR_VERSION
     <<"\",\"cpp_standard\":17,\"compiler\":\""
#ifdef __VERSION__
     <<__VERSION__
#else
     <<"unknown"
#endif
     <<"\",\"fixture_seed\":"<<hot::seed<<",\"warmup_events\":"<<hot::warmups
     <<",\"penalty_rho\":"<<hot::rho<<",\"qp_iteration_cap\":"<<hot::cap
     <<",\"absolute_tolerance\":"<<hot::tolerance<<",\"combinations\":[\n";
    bool first=true;
    for(int n:{2,4,8}) for(int h:{10,20,40}){
      const auto row=audit(n,h,count);
      if(!first) std::cout<<",\n";
      first=false;
      std::cout<<row<<std::flush;
      std::cerr<<"Completed pure C++ "<<n<<'x'<<h<<": "<<count<<" events\n";
    }
    std::cout<<"\n]}\n";
  }catch(const std::exception& e){std::cerr<<"hotloop: "<<e.what()<<'\n'; return EXIT_FAILURE;}
}
