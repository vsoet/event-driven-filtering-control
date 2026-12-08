#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include "hotloop.hpp"

namespace py=pybind11;
PYBIND11_MODULE(edfc_hotloop,m){
  py::class_<hot::Kernel>(m,"Kernel")
    .def(py::init<int,int,std::size_t>())
    .def("step",[](hot::Kernel& k,std::size_t i) {
      hot::Trial t;
      { const hot::NoMalloc guard; t=k.step(i); }
      return py::make_tuple(t.action,t.iterations,t.success);
    })
    .def("reset",&hot::Kernel::reset)
    // Diagnostics are never invoked by the timed dispatch loop.
    .def("diagnostic_event",[](const hot::Kernel& k,std::size_t i) {
      if(i>=k.count) throw std::out_of_range("fixture event index");
      const auto& e=k.events[i];
      return py::make_tuple(e.dt,e.channel,e.observation,e.burst,hot::V(k.phis.col(i)),
                            hot::V(k.gs.col(i)),hot::V(k.qs.col(i)),hot::V(k.obs.col(e.channel)));
    })
    .def("diagnostic_constants",[](const hot::Kernel& k) {
      return py::make_tuple(k.H,k.F,k.Rmap,k.hawkes.mu,k.hawkes.alpha,k.hawkes.beta,hot::bound);
    })
    .def("diagnostic_state",[](const hot::Kernel& k) {
      return py::make_tuple(k.mean,k.cov,k.z,k.split,k.gradient);
    });
}
