#pragma once
#include <Eigen/Core>
#include <cstdint>
#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace edfc {
using Vec2 = Eigen::Vector2d;
using Mat2 = Eigen::Matrix<double,2,2,Eigen::RowMajor>;

struct Hawkes2 {
  Vec2 mu;
  Mat2 alpha,beta;
  Hawkes2(Vec2 m,Mat2 a,Mat2 b):mu(m),alpha(a),beta(b) {
    if (!m.allFinite() || !a.allFinite() || !b.allFinite() ||
        (m.array()<=0.).any() || (a.array()<0.).any() || (b.array()<=0.).any())
      throw std::invalid_argument("invalid nonnegative Hawkes parameters");
    const Mat2 k=a.cwiseQuotient(b);
    if (!k.allFinite()) throw std::invalid_argument("nonfinite branching matrix");
    const double rho=(k(0,0)+k(1,1)+std::hypot(k(0,0)-k(1,1),2.*std::sqrt(k(0,1))*std::sqrt(k(1,0))))/2.;
    if (!(rho<1.)) throw std::invalid_argument("branching radius must be below one");
  }
  Mat2 decay(const Mat2& z,double dt) const { return (z.array()*(-dt*beta.array()).exp()).matrix(); }
  Vec2 intensity(const Mat2& z) const { return mu+z.rowwise().sum(); }
  Mat2 jump(Mat2 z,int channel) const { z.col(channel)+=alpha.col(channel); return z; }
  double integrated_total(const Mat2& z,double dt) const {
    double h=mu.sum()*dt;
    for (int i=0;i<2;++i) for(int j=0;j<2;++j)
      h+=z(i,j)*(-std::expm1(-dt*beta(i,j)))/beta(i,j);
    return h;
  }
  std::vector<std::pair<double,int>> simulate(double horizon,std::uint64_t seed,
                                                Mat2 z,std::size_t cap) const {
    if (!std::isfinite(horizon) || horizon<0. || cap<1 || !z.allFinite() || (z.array()<0.).any())
      throw std::invalid_argument("invalid simulation horizon or state");
    std::mt19937_64 rng(seed);
    auto uniform=[&rng](){return std::generate_canonical<double,53>(rng);};
    double t=0.;
    std::vector<std::pair<double,int>> data;
    while (t<horizon) {
      const double envelope=intensity(z).sum();
      if (!std::isfinite(envelope)) throw std::runtime_error("intensity overflow");
      const double dt=-std::log1p(-uniform())/envelope;
      if (!(t+dt>t)) throw std::runtime_error("event clock failed to advance");
      t+=dt;
      if (t>=horizon) break;
      z=decay(z,dt);
      const Vec2 current=intensity(z);
      const double v=envelope*uniform();
      if (v<current.sum()) {
        if (data.size()>=cap) throw std::runtime_error("event cap exceeded");
        const int m=v<current[0] ? 0:1;
        data.emplace_back(t,m);
        z=jump(z,m);
      }
    }
    return data;
  }
};
}
