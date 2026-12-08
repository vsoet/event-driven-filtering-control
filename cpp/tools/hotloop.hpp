#pragma once
#include "edfc/hawkes.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

namespace hot {
using V=Eigen::VectorXd;
using M=Eigen::MatrixXd;
struct NoMalloc {
  const bool previous=Eigen::internal::is_malloc_allowed();
  NoMalloc(){Eigen::internal::set_is_malloc_allowed(false);}
  ~NoMalloc(){Eigen::internal::set_is_malloc_allowed(previous);}
  NoMalloc(const NoMalloc&)=delete;
};
struct Event {
  double dt,observation;
  int channel;
  bool burst;
};
struct Trial {
  double action,primal,dual;
  int iterations;
  bool success;
};

constexpr double bound=.65, rho=.24, tolerance=1e-7;
constexpr int cap=400;
constexpr std::size_t warmups=2000;
constexpr std::uint64_t seed=7822026;

class Kernel {
 public:
  const int n,N;
  const std::size_t count;
  std::vector<Event> events;
  edfc::Hawkes2 hawkes;
  edfc::Mat2 z=edfc::Mat2::Zero();
  M phis,gs,qs,obs,H,F,lower_factor,cov,post,tmp,Rmap;
  V mean,pred,ph,innovation_row,gradient,x,y,split,rhs;
  double action=0.;
  bool was_setup=false;
  Kernel(int nx,int horizon,std::size_t total):
    n(valid_n(nx)),N(valid_N(horizon)),count(valid_count(total)),
    hawkes(edfc::Vec2(5.,7.),(edfc::Mat2()<<3.3,2.,1.2,4.).finished(),
           (edfc::Mat2()<<11.,8.,7.,12.).finished()),
    phis(n,count),gs(n,count),qs(n,count),obs(n,2),H(N,N),F(N,n),lower_factor(N,N),
    cov(n,n),post(n,n),tmp(n,n),Rmap(N,4),mean(n),pred(n),ph(n),innovation_row(n),
    gradient(N),x(N),y(N),split(N),rhs(N) {
    make_fixture();
    setup_qp();
    reset();
  }
  static int valid_n(int n) {
    if(n!=2 && n!=4 && n!=8) throw std::invalid_argument("n must be 2, 4 or 8");
    return n;
  }
  static int valid_N(int N) {
    if(N!=10 && N!=20 && N!=40) throw std::invalid_argument("N must be 10, 20 or 40");
    return N;
  }
  static std::size_t valid_count(std::size_t count) {
    if(count<1 || count>2'000'000) throw std::invalid_argument("unsupported sample count");
    return count;
  }
  void reset(){
    z.setZero();mean.setZero();cov.setIdentity();cov*=.4;
    x.setZero();y.setZero();split.setZero();action=0.;
  }
  void make_fixture(){
    auto arrivals=hawkes.simulate(double(count)*.12+20.,seed,edfc::Mat2::Zero(),count*8+10000);
    if(arrivals.size()<count) throw std::runtime_error("fixture has too few events");
    events.reserve(count);
    std::mt19937_64 generator(seed+1);
    std::normal_distribution<double> noise;
    double last=0.;
    double stress=0.;
    double last_obs[2]={0.,0.};
    for(int j=0;j<n;++j) {
      obs(j,0)= (j==0?1.:.17/(j+1));
      obs(j,1)= (j==1?1.:.13/(j+1));
    }
    for(std::size_t i=0;i<count;++i){
      const auto [t,c]=arrivals[i];
      const double dt=t-last;last=t;
      const bool impulse=i%313==73 || i%313==74 || i%313==75;
      if(impulse) stress+=(i/313)%2?-.95:.95;
      else stress*=std::exp(-4.*dt);
      last_obs[c]=.92*last_obs[c]+.08*(.35*std::sin(.17*t+c)+stress)+.04*noise(generator);
      events.push_back({dt,last_obs[c],c,impulse});
      for(int j=0;j<n;++j){
        const double a=-.45-.14*j,b=1./(1.+.45*j),s=.13+.04*j;
        phis(j,i)=std::exp(a*dt);
        gs(j,i)=b*std::expm1(a*dt)/a;
        qs(j,i)=s*s*std::expm1(2.*a*dt)/(2.*a);
      }
    }
  }
  void setup_qp(){
    // Exact deterministic ZOH prediction with diagonal drift. Each of four
    // present excitation states contributes a deterministic expected-load proxy
    // profile. The replay is a numerical fixture, not a controller outcome study.
    constexpr double dt=.09;
    H.setIdentity(); H*=.11;
    F.setZero(); Rmap.setZero();
    for(int j=0;j<n;++j){
      const double a=-.45-.14*j,b=1./(1.+.45*j),gain=b*std::expm1(a*dt)/a;
      const double phi=std::exp(a*dt);
      double aff=1.;
      V response=V::Zero(N);
      Eigen::Matrix<double,4,1> exog=Eigen::Matrix<double,4,1>::Zero();
      for(int k=0;k<N;++k){
        response*=phi;
        response[k]+=gain;
        aff*=phi;
        for(int ell=0;ell<4;++ell){
          const double fade=std::exp(-double(k)*dt*(.9+.25*ell));
          exog[ell]=phi*exog[ell]+gain*.023*fade*(ell%2?1.:-1.);
        }
        const double w=(k==N-1?1.8:.6)/(1.+j);
        H.noalias()+=2.*w*response*response.transpose();
        F.col(j).noalias()+=2.*w*aff*response;
        Rmap.noalias()+=2.*w*response*exog.transpose();
      }
    }
    M augmented=H;
    augmented.diagonal().array()+=rho;
    Eigen::LLT<M> llt(augmented);
    if(llt.info()!=Eigen::Success) throw std::runtime_error("hot-loop model is not SPD");
    lower_factor=llt.matrixL();
    was_setup=true;
  }
  void filtering(std::size_t i){
    const auto& e=events[i];
    const auto phi=phis.col(i);
    const double measurement_variance=.09+.02*e.channel;
    innovation_row=obs.col(e.channel);
    pred.array()=phi.array()*mean.array()+gs.col(i).array()*action;
    for(int c=0;c<n;++c) for(int r=0;r<n;++r)
      tmp(r,c)=phi[r]*cov(r,c)*phi[c];
    tmp.diagonal()+=qs.col(i);
    ph.noalias()=tmp*innovation_row;
    const double S=innovation_row.dot(ph)+measurement_variance;
    const double residual=e.observation-innovation_row.dot(pred);
    if(!(S>0.) || !std::isfinite(S)) throw std::runtime_error("innovation variance invalid");
    mean=pred+(residual/S)*ph;
    // Algebraically equivalent to the Joseph update in exact arithmetic
    // for its optimal scalar gain. Direct rank-one form for this SPD fixture.
    const double invS=1./S;
    for(int c=0;c<n;++c) for(int r=0;r<=c;++r)
      post(c,r)=post(r,c)=tmp(r,c)-invS*ph[r]*ph[c];
    cov.swap(post);
    z=hawkes.jump(hawkes.decay(z,e.dt),e.channel);
  }
  Trial optimization(){
    gradient.noalias()=F*mean;
    Eigen::Map<const Eigen::Matrix<double,4,1>> edge(z.data());
    gradient.noalias()+=Rmap*edge;
    double p=0.,d=0.;
    int j;
    for(j=1;j<=cap;++j){
      rhs.array()=-gradient.array()+rho*(split.array()-y.array());
      lower_factor.triangularView<Eigen::Lower>().solveInPlace(rhs);
      lower_factor.transpose().triangularView<Eigen::Upper>().solveInPlace(rhs);
      p=d=0.;
      for(int k=0;k<N;++k){
        const double old=split[k];
        split[k]=std::clamp(rhs[k]+y[k],-bound,bound);
        const double change=rhs[k]-split[k];
        y[k]+=change;
        p=std::max(p,std::abs(change));
        d=std::max(d,rho*std::abs(old-split[k]));
      }
      if(std::max(p,d)<=tolerance) break;
    }
    x=rhs;
    action=split[0];
    return {action,p,d,std::min(j,cap),j<=cap};
  }
  Trial step(std::size_t i){
    if(i>=count) throw std::out_of_range("fixture event index");
    filtering(i);
    return optimization();
  }
  double explicit_kkt() const {
    const V grad=H*split+gradient;
    const V projected=(split-grad).cwiseMax(-bound).cwiseMin(bound);
    return (split-projected).lpNorm<Eigen::Infinity>();
  }
};

inline double quantile(const std::vector<double>& sorted,double q) {
  if(sorted.empty()) return 0.;
  const double i=q*(sorted.size()-1);
  const auto a=std::size_t(i), b=std::min(a+1,sorted.size()-1);
  return sorted[a]+(sorted[b]-sorted[a])*(i-double(a));
}
}
