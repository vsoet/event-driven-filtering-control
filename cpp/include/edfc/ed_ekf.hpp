#pragma once
#include "hawkes.hpp"
#include <unsupported/Eigen/MatrixFunctions>

namespace edfc {
struct Transition2 { Mat2 phi; Vec2 g; Mat2 q; };
inline Transition2 discretize2(const Mat2& a,const Vec2& b,const Mat2& sigma,double dt) {
  Eigen::Matrix3d input=Eigen::Matrix3d::Zero();
  input.topLeftCorner<2,2>()=a; input.topRightCorner<2,1>()=b;
  Eigen::Matrix4d van=Eigen::Matrix4d::Zero();
  van.topLeftCorner<2,2>()=a; van.topRightCorner<2,2>()=sigma*sigma.transpose();
  van.bottomRightCorner<2,2>()=-a.transpose();
  const double growth=a.cwiseAbs().colwise().sum().maxCoeff()*dt;
  if(!std::isfinite(growth)) throw std::runtime_error("transition scale overflow");
  const int k=growth>8.? int(std::ceil(std::log2(growth/8.))):0;
  const double h=std::ldexp(dt,-k);
  const Eigen::Matrix3d input_exp=(h*input).exp();
  const Eigen::Matrix4d van_exp=(h*van).exp();
  Mat2 phi=van_exp.topLeftCorner<2,2>();
  Vec2 g=input_exp.topRightCorner<2,1>();
  Mat2 q=van_exp.topRightCorner<2,2>()*phi.transpose();
  for(int i=0;i<k;++i){
    g=(g+phi*g).eval();q=(q+phi*q*phi.transpose()).eval();phi=(phi*phi).eval();
  }
  return {phi,g,0.5*(q+q.transpose())};
}
struct KF2 {Vec2 mean; Mat2 cov; double log_likelihood;};
inline KF2 kf_step2(const Vec2& m,const Mat2& p,const Mat2& phi,const Vec2& g,
                    const Mat2& q,double u,const Vec2& h,double r,double obs) {
  const Vec2 pred=phi*m+g*u;
  const Mat2 pp=phi*p*phi.transpose()+q;
  const Vec2 ph=pp*h;
  const double s=h.dot(ph)+r, inn=obs-h.dot(pred);
  if (!(s>0.) || !std::isfinite(s)) throw std::invalid_argument("invalid innovation variance");
  const Vec2 k=ph/s;
  const Mat2 a=Mat2::Identity()-k*h.transpose();
  const Mat2 out=a*pp*a.transpose()+r*k*k.transpose();
  return {pred+k*inn,0.5*(out+out.transpose()),-0.5*(std::log(6.2831853071795864769*s)+inn*inn/s)};
}
// Only the bounded-size Eigen sections inside scope are claimed allocation-free.
class EigenNoMalloc {
#ifdef EIGEN_RUNTIME_NO_MALLOC
  const bool previous=Eigen::internal::is_malloc_allowed();
 public:
  EigenNoMalloc(){Eigen::internal::set_is_malloc_allowed(false);}
  ~EigenNoMalloc(){Eigen::internal::set_is_malloc_allowed(previous);}
#else
 public:
  EigenNoMalloc()=default;
#endif
};
}
