#pragma once
#include "hawkes.hpp"
#include <limits>
#include <algorithm>

namespace edfc {
inline double normalize_log_weights(const double* logw,std::ptrdiff_t n,double* weights) {
  if(n<1) throw std::invalid_argument("expected nonempty log weights");
  double max=-INFINITY,sum=0.,sumsq=0.;
  for(std::ptrdiff_t j=0;j<n;++j) {
    if(std::isnan(logw[j]) || logw[j]==INFINITY) throw std::invalid_argument("invalid log weights");
    max=std::max(max,logw[j]);
  }
  if(!std::isfinite(max)) throw std::invalid_argument("all particles have zero likelihood");
  for(std::ptrdiff_t j=0;j<n;++j) { weights[j]=std::exp(logw[j]-max);sum+=weights[j]; }
  for(std::ptrdiff_t j=0;j<n;++j) { weights[j]/=sum;sumsq+=weights[j]*weights[j]; }
  return 1./sumsq;
}
// Deterministic systematic resampling given q ~ Uniform[0,1).
inline void systematic(const double* w,std::ptrdiff_t n,double q,std::int64_t* out) {
  if (n<=0 || !(q>=0. && q<1.)) throw std::invalid_argument("invalid weights/offset");
  double total=0.;
  for(std::ptrdiff_t i=0;i<n;++i) {
    if (!std::isfinite(w[i]) || w[i]<0.) throw std::invalid_argument("invalid weight");
    total+=w[i];
  }
  if (!(total>0.) || !std::isfinite(total)) throw std::invalid_argument("invalid total weight");
  std::ptrdiff_t j=0; double cumulative=w[j];
  for(std::ptrdiff_t i=0;i<n;++i) {
    const double p=total*std::min(std::nextafter(1.,0.),(double(i)+q)/double(n));
    while(j+1<n && p>=cumulative) cumulative+=w[++j];
    out[i]=j;
  }
}
struct ParticleStep2 {
  Vec2 state;
  double log_weight;
};
// Conditional on supplied process draw, excitation-hypothesis increment and
// optional Gaussian event mark. Reserve RNG and scheduling for the driver.
inline ParticleStep2 particle_move_weight2(
  const Vec2& state,const Mat2& phi,const Vec2& deterministic,const Vec2& process_draw,
  double log_weight,double arrival_increment,const Vec2* mark_row,double variance,double mark) {
  const Vec2 x=phi*state+deterministic+process_draw;
  double w=log_weight+arrival_increment;
  if(mark_row) {
    const double error=mark-mark_row->dot(x);
    w-=.5*(error*error/variance);
  }
  return {x,w};
}

// Likelihood contribution for one fixed parameter hypothesis.
// Each path update returns its joint gap/event log likelihood and next state.
inline std::pair<Mat2,double> arrival2(const Hawkes2& hawkes,const Mat2& z,double dt,int m) {
  const auto pre=hawkes.decay(z,dt);
  const double log_like=-hawkes.integrated_total(z,dt)+std::log(hawkes.intensity(pre)[m]);
  return {hawkes.jump(pre,m),log_like};
}
}
