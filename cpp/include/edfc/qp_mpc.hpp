#pragma once
#include <Eigen/Cholesky>
#include <algorithm>
#include <stdexcept>
#include <cmath>

namespace edfc {
using Matrix=Eigen::MatrixXd;
using RowMatrix=Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
using Vector=Eigen::VectorXd;
struct QPResult {Vector x; bool success; int iterations; double primal,dual;};
inline QPResult solve_qp(const Eigen::Ref<const RowMatrix>& h,const Eigen::Ref<const Vector>& f,const Eigen::Ref<const RowMatrix>& c,const Eigen::Ref<const Vector>& lower,
                         const Eigen::Ref<const Vector>& upper,double rho,double tol,int max_iter) {
  const auto n=f.size(),m=lower.size();
  if (n==0 || m==0 || h.rows()!=n || h.cols()!=n || c.rows()!=m || c.cols()!=n || upper.size()!=m
      || !h.allFinite() || !f.allFinite() || !c.allFinite() || !std::isfinite(rho) || rho<=0.
      || !std::isfinite(tol) || tol<=0. || max_iter<1 || (h-h.transpose()).cwiseAbs().maxCoeff()>1e-12)
    throw std::invalid_argument("invalid dense QP data");
  for(Eigen::Index i=0;i<m;++i)
    if(std::isnan(lower[i]) || std::isnan(upper[i]) || lower[i]>upper[i]
       || lower[i]==INFINITY || upper[i]==-INFINITY)
      throw std::invalid_argument("invalid bounds");
  Eigen::LLT<Matrix> strictly_convex(h);
  if(strictly_convex.info()!=Eigen::Success) throw std::invalid_argument("H must be positive definite");
  Eigen::LLT<Matrix> factor(h+rho*c.transpose()*c);
  if(factor.info()!=Eigen::Success) throw std::runtime_error("QP factorization failed");
  auto project=[&](Vector& v){ for(Eigen::Index i=0;i<m;++i) v[i]=std::clamp(v[i],lower[i],upper[i]); };
  Vector x=Vector::Zero(n), z=Vector::Zero(m), y=Vector::Zero(m), cx(m), rhs(n), stationarity(n), tmp(m);
  project(z);
  double p=INFINITY,d=INFINITY;
  for(int i=1;i<=max_iter;++i){
    tmp=z-y;
    rhs=-f+rho*c.transpose()*tmp;
    x=factor.solve(rhs);
    cx.noalias()=c*x;
    z=cx+y; project(z);
    tmp=cx-z; y+=tmp;
    p=tmp.lpNorm<Eigen::Infinity>();
    stationarity=h*x+f+rho*c.transpose()*y;
    d=stationarity.lpNorm<Eigen::Infinity>();
    if(!std::isfinite(p) || !std::isfinite(d))
      throw std::runtime_error("nonfinite QP iterate");
    if(std::max(p,d)<=tol) {
      const double violation=std::max({0.,(lower-cx).maxCoeff(),(cx-upper).maxCoeff()});
      return {x,true,i,violation,d};
    }
  }
  const double violation=std::max({0.,(lower-cx).maxCoeff(),(cx-upper).maxCoeff()});
  return {x,false,max_iter,violation,d};
}
}
