#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include "edfc/ed_ekf.hpp"
#include "edfc/ed_pf.hpp"
#include "edfc/qp_mpc.hpp"

namespace py=pybind11;
using namespace edfc;
using namespace pybind11::literals;
using In=py::array_t<double,py::array::c_style>;
inline void require_aligned(const In& a) {
  if (reinterpret_cast<std::uintptr_t>(a.data()) % alignof(double))
    throw py::value_error("input must be aligned for float64 reads");
}
inline void validate(const In& a, const char* name,int cols) {
  require_aligned(a);
  if ((cols==1 && (a.ndim()!=1 || a.shape(0)!=2)) ||
      (cols==2 && (a.ndim()!=2 || a.shape(0)!=2 || a.shape(1)!=2)))
    throw py::value_error(std::string(name)+(cols==1?" must have shape (2,)":" must have shape (2,2)"));
}
inline Eigen::Map<const Vec2> vec(const In& a, const char* name) {validate(a,name,1);return Eigen::Map<const Vec2>(a.data());}
inline Eigen::Map<const Mat2> mat(const In& a, const char* name) {validate(a,name,2);return Eigen::Map<const Mat2>(a.data());}
inline void state(const Mat2& z,double dt) {
  if(!z.allFinite() || (z.array()<0.).any() || !std::isfinite(dt) || dt<0.)
    throw std::invalid_argument("invalid excitation or interval");
}
template<class T> py::array_t<double> arr_v(const T& value) {
  py::array_t<double> out(value.size());
  Eigen::Map<Vector> m(out.mutable_data(),value.size()); m=value;
  return out;
}
inline py::array_t<double> arr_m(const Mat2& value) {
  py::array_t<double> out({2,2});
  Eigen::Map<Mat2> m(out.mutable_data()); m=value;
  return out;
}

PYBIND11_MODULE(edfc_native,m) {
  m.doc()="C++17 native academic research kernels; no real-time claim";
  m.attr("build_config")=py::dict("Eigen"_a=std::to_string(EIGEN_WORLD_VERSION)+"."+std::to_string(EIGEN_MAJOR_VERSION)+"."+std::to_string(EIGEN_MINOR_VERSION),
                                  "pybind11"_a=std::to_string(PYBIND11_VERSION_MAJOR)+"."+std::to_string(PYBIND11_VERSION_MINOR)+"."+std::to_string(PYBIND11_VERSION_PATCH),
                                  "cpp_standard"_a=17);
  m.def("discretize2",[](const In& a,const In& b,const In& sigma,double dt) {
    auto A=mat(a,"A"), S=mat(sigma,"Sigma"); auto B=vec(b,"B");
    if(!A.allFinite() || !B.allFinite() || !S.allFinite() || !std::isfinite(dt) || dt<0.)
      throw std::invalid_argument("invalid diffusion parameters or interval");
    auto z=discretize2(A,B,S,dt);
    if(!z.phi.allFinite() || !z.g.allFinite() || !z.q.allFinite())
      throw std::runtime_error("transition overflow");
    return py::make_tuple(arr_m(z.phi),arr_v(z.g),arr_m(z.q));
  },py::arg("a").noconvert(),py::arg("b").noconvert(),py::arg("sigma").noconvert(),py::arg("dt"));
  m.def("kf_step2",[](const In& mean,const In& cov,const In& phi,const In& g,const In& q,
                      double u,const In& h,double r,double y) {
    auto M=vec(mean,"mean"), G=vec(g,"G"), H=vec(h,"H");
    auto P=mat(cov,"covariance"), F=mat(phi,"Phi"), Q=mat(q,"Q");
    if(!M.allFinite() || !P.allFinite() || !F.allFinite() || !G.allFinite() || !Q.allFinite() ||
       !H.allFinite() || !std::isfinite(u) || !(r>0.) || !std::isfinite(r) || !std::isfinite(y))
      throw std::invalid_argument("invalid Kalman inputs");
    KF2 z;
    { EigenNoMalloc guard; z=kf_step2(M,P,F,G,Q,u,H,r,y); }
    if(!z.mean.allFinite() || !z.cov.allFinite() || !std::isfinite(z.log_likelihood))
      throw std::runtime_error("nonfinite Kalman result");
    return py::make_tuple(arr_v(z.mean),arr_m(z.cov),z.log_likelihood);
  },py::arg("mean").noconvert(),py::arg("cov").noconvert(),py::arg("phi").noconvert(),
    py::arg("g").noconvert(),py::arg("q").noconvert(),py::arg("u"),py::arg("h").noconvert(),
    py::arg("r"),py::arg("observation"));
  py::class_<Hawkes2>(m,"Hawkes2")
    .def(py::init([](const In& mu,const In& alpha,const In& beta) {
      return Hawkes2(vec(mu,"mu"),mat(alpha,"alpha"),mat(beta,"beta"));
    }),py::arg("mu").noconvert(),py::arg("alpha").noconvert(),py::arg("beta").noconvert())
    .def("decay",[](const Hawkes2& p,const In& z,double dt){
      auto Z=mat(z,"excitation");state(Z,dt);Mat2 out;
      { EigenNoMalloc guard; out=p.decay(Z,dt); } return arr_m(out);
    },py::arg("excitation").noconvert(),py::arg("dt"))
    .def("intensity",[](const Hawkes2& p,const In& z){
      auto Z=mat(z,"excitation");state(Z,0.);Vec2 out;
      { EigenNoMalloc guard; out=p.intensity(Z); } return arr_v(out);
    },py::arg("excitation").noconvert())
    .def("jump",[](const Hawkes2& p,const In& z,int m){
      auto Z=mat(z,"excitation");state(Z,0.);Mat2 out;
      if(m<0 || m>=2) throw py::value_error("invalid channel");
      { EigenNoMalloc guard;out=p.jump(Z,m); } return arr_m(out);
    },py::arg("excitation").noconvert(),py::arg("channel"))
    .def("integrated_total",[](const Hawkes2& p,const In& z,double dt){
      auto Z=mat(z,"excitation");state(Z,dt);
      EigenNoMalloc guard;return p.integrated_total(Z,dt);
    },py::arg("excitation").noconvert(),py::arg("dt"))
    .def("mean_excitations",[](const Hawkes2& p,const In& z,double dt){
      auto Z=mat(z,"excitation");state(Z,dt);
      Eigen::Matrix<double,5,5> gen=Eigen::Matrix<double,5,5>::Zero();
      Eigen::Matrix<double,5,1> start;
      for(int i=0;i<2;++i)for(int j=0;j<2;++j){
        const int k=2*i+j;
        gen(k,k)-=p.beta(i,j);
        gen(k,2*j)+=p.alpha(i,j);
        gen(k,2*j+1)+=p.alpha(i,j);
        gen(k,4)=p.alpha(i,j)*p.mu[j];
        start[k]=Z(i,j);
      }
      start[4]=1.;
      const Eigen::Matrix<double,5,1> result=(dt*gen).exp()*start;
      if(!result.allFinite()) throw std::runtime_error("Hawkes forecast overflow");
      Mat2 out;out<<result[0],result[1],result[2],result[3];
      return arr_m(out);
    },py::arg("excitation").noconvert(),py::arg("dt"))
    .def("simulate",[](const Hawkes2& p,double horizon,std::uint64_t seed,const In& initial,std::size_t cap) {
      auto z=mat(initial,"excitation");
      auto out=p.simulate(horizon,seed,z,cap);
      py::array_t<double> times(out.size()); py::array_t<std::int64_t> channels(out.size());
      for(std::size_t j=0;j<out.size();++j){times.mutable_at(j)=out[j].first;channels.mutable_at(j)=out[j].second;}
      return py::make_tuple(times,channels);
    },py::arg("horizon"),py::arg("seed"),py::arg("initial").noconvert(),py::arg("max_events")=1000000)
    .def("arrival",[](const Hawkes2& p,const In& z,double dt,int channel) {
      auto Z=mat(z,"excitation");state(Z,dt);
      if(channel<0 || channel>=2) throw py::value_error("invalid channel");
      std::pair<Mat2,double> out;
      { EigenNoMalloc guard; out=arrival2(p,Z,dt,channel); }
      return py::make_tuple(arr_m(out.first),out.second);
    },py::arg("excitation").noconvert(),py::arg("dt"),py::arg("channel"));
  m.def("normalize_log_weights",[](const In& w) {
    require_aligned(w);
    if(w.ndim()!=1 || w.size()<1) throw py::value_error("expected a nonempty log-weight vector");
    py::array_t<double> out(w.size());
    const double ess=normalize_log_weights(w.data(),w.size(),out.mutable_data());
    return py::make_tuple(out,ess);
  },py::arg("log_weights").noconvert());
  m.def("particle_step2",[](const In& state,const In& logw,const In& increments,
    const py::array_t<std::int64_t,py::array::c_style>& modes,const In& phase,
    const In& phi,const In& drift,const py::object& mark_row,double mark_var,double mark) {
    for(const auto* p:{&state,&logw,&increments,&phase})require_aligned(*p);
    const auto F=mat(phi,"Phi"); const auto D=vec(drift,"drift");
    const auto n=state.ndim()==2?state.shape(0):0;
    const auto nm=phase.ndim()==1?phase.size():0;
    if(reinterpret_cast<std::uintptr_t>(modes.data()) % alignof(std::int64_t))
      throw py::value_error("modes must be aligned for int64 reads");
    if(n<1 || state.shape(1)!=2 || increments.ndim()!=2 || increments.shape(0)!=n ||
       increments.shape(1)!=2 || logw.ndim()!=1 || logw.size()!=n || modes.ndim()!=1 || modes.size()!=n || nm<1
       || !F.allFinite() || !D.allFinite())
      throw py::value_error("invalid particle array shapes or transition");
    Vec2 H;const Vec2* obs=nullptr;
    if(!mark_row.is_none()) {
      if(!py::isinstance<In>(mark_row)) throw py::type_error("mark_row requires contiguous float64");
      H=vec(py::reinterpret_borrow<In>(mark_row),"mark_row");obs=&H;
      if(!H.allFinite() || !std::isfinite(mark_var) || !(mark_var>0.) || !std::isfinite(mark))
        throw py::value_error("invalid Gaussian observation");
    }
    py::array_t<double> X({n,py::ssize_t(2)}), W(n), normalized(n), mode_weights(nm);
    std::fill_n(mode_weights.mutable_data(),nm,0.);
    Vec2 mean=Vec2::Zero(), variance=Vec2::Zero();
    double ess;
    {
      EigenNoMalloc guard;
      for(py::ssize_t i=0;i<n;++i){
        const Eigen::Map<const Vec2> x(state.data()+2*i), draw(increments.data()+2*i);
        Eigen::Map<Vec2> y(X.mutable_data()+2*i);
        const auto j=modes.data()[i];
        if(j<0 || j>=nm) throw py::value_error("mode out of range");
        const auto q=particle_move_weight2(x,F,D,draw,logw.data()[i],phase.data()[j],obs,mark_var,mark);
        if(!q.state.allFinite()) throw py::value_error("nonfinite particle state");
        y=q.state; W.mutable_data()[i]=q.log_weight;
      }
      ess=normalize_log_weights(W.data(),n,normalized.mutable_data());
      for(py::ssize_t i=0;i<n;++i){
        const Eigen::Map<const Vec2> x(X.data()+2*i);
        mean+=normalized.data()[i]*x;
        mode_weights.mutable_data()[modes.data()[i]]+=normalized.data()[i];
      }
      for(py::ssize_t i=0;i<n;++i){
        const Eigen::Map<const Vec2> x(X.data()+2*i);
        variance.array()+=normalized.data()[i]*(x-mean).array().square();
      }
    }
    return py::make_tuple(X,W,normalized,ess,arr_v(mean),arr_v(variance),mode_weights);
  },py::arg("state").noconvert(),py::arg("log_weights").noconvert(),
    py::arg("process_and_jump_draws").noconvert(),py::arg("modes").noconvert(),
    py::arg("arrival_increments_by_mode").noconvert(),
    py::arg("phi").noconvert(),py::arg("drift").noconvert(),py::arg("mark_row")=py::none(),
    py::arg("mark_variance")=1.,py::arg("mark")=0.);
  m.def("systematic_resample",[](const In& w,double offset) {
    require_aligned(w);if(w.ndim()!=1) throw py::value_error("weights must be a vector");
    py::array_t<std::int64_t> out(w.size());
    systematic(w.data(),w.size(),offset,out.mutable_data());
    return out;
  },py::arg("weights").noconvert(),py::arg("offset"));
  m.def("solve_qp",[](const In& h,const In& f,const In& c,const In& lo,const In& hi,
                      double rho,double tol,int max_iter) {
    for(const auto* p:{&h,&f,&c,&lo,&hi})require_aligned(*p);
    if(h.ndim()!=2 || c.ndim()!=2 || f.ndim()!=1 || lo.ndim()!=1 || hi.ndim()!=1)
      throw py::value_error("invalid QP array ranks");
    const Eigen::Map<const RowMatrix> H(h.data(),h.shape(0),h.shape(1)), C(c.data(),c.shape(0),c.shape(1));
    const Eigen::Map<const Vector> F(f.data(),f.size()), L(lo.data(),lo.size()), U(hi.data(),hi.size());
    const auto out=solve_qp(H,F,C,L,U,rho,tol,max_iter);
    return py::make_tuple(arr_v(out.x),out.success,out.iterations,out.primal,out.dual);
  },py::arg("h").noconvert(),py::arg("f").noconvert(),py::arg("c").noconvert(),
    py::arg("lower").noconvert(),py::arg("upper").noconvert(),py::arg("rho")=1.,
    py::arg("tol")=1e-8,py::arg("max_iter")=12000);
}
