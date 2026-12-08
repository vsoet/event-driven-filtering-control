#include "edfc/ed_ekf.hpp"
#include "edfc/ed_pf.hpp"
#include "edfc/qp_mpc.hpp"
#include <cassert>

int main() {
  using namespace edfc;
  const Vec2 m(0.,0.), g(.2,0.), h(1.,0.);
  const Mat2 eye=Mat2::Identity(), q=.1*eye;
  Mat2 alpha; alpha<<.1,.4,.2,.3;
  Mat2 beta; beta<<1.,2.,3.,4.;
  const Hawkes2 model(Vec2(1.,2.),alpha,beta);
  {
    EigenNoMalloc guard;
    const auto kf=kf_step2(m,eye,eye,g,q,1.,h,.2,.25);
    assert(std::abs(kf.mean[0]-(.2+1.1/1.3*.05))<1e-13);
    assert(std::abs(kf.cov(0,0)-1.1*.2/1.3)<1e-13);
    const auto res=arrival2(model,Mat2::Zero(),.5,0);
    assert(std::abs(res.second+1.5)<1e-13 && res.first.col(0).isApprox(alpha.col(0)));
    const double w[]={0.1,.4,.5};
    std::int64_t a[3]={};
    systematic(w,3,.5,a);
    assert(a[0]==1 && a[1]==2 && a[2]==2);
  }
  const auto step=discretize2(-.2*eye,g,eye,.25);
  assert(std::abs(step.phi(0,0)-std::exp(-.05))<1e-13);
  assert(std::abs(step.q(0,0)+std::expm1(-.1)/.4)<1e-13);
  const auto data=model.simulate(10.,123,Mat2::Zero(),1000);
  assert(!data.empty());
  for(std::size_t i=0;i<data.size();++i)
    assert(data[i].first>0. && data[i].first<10. && (i==0 || data[i].first>data[i-1].first));
  RowMatrix H=eye,C(3,2); C<<1.,0.,0.,1.,1.,1.;
  Vector f(2),lo(3),hi(3); f<<-2.,-2.;lo<<-1.,-1.,-INFINITY;hi<<1.,1.,1.;
  const auto qp=solve_qp(H,f,C,lo,hi,1.,1e-9,12000);
  assert(qp.success && qp.x.isApprox(Vector::Constant(2,.5),1e-8));
}
