"use strict";
const assert=require("node:assert/strict");
const engine=require("../website/playground/engine.js");
const args=["finance",.68,.8,43];
const ref=engine.run(...args);
assert.deepEqual(engine.run(...args),ref);
assert.notDeepEqual(engine.run("finance",.26,.8,43).events,ref.events);
assert.notDeepEqual(engine.run("finance",.68,.8,44).events,ref.events);
for(const track of ["finance","rotor"])for(const ratio of [.05,.25,.68,.87])for(const bound of [.3,.9,1.6]){
  const result=engine.run(track,ratio,bound,43);
  assert.equal(result.rows.length,49);
  assert.ok(result.events.every((e,k)=>e.t<12&&(!k||result.events[k-1].t<e.t)));
  assert.ok(Object.values(result.rmse).every(Number.isFinite));
  for(const label of ["nominal","aware"]){
    const c=result[label];
    assert.ok(Number.isFinite(c.cost));
    if(track==="finance")assert.ok(c.rows.every(r=>Math.abs(r.x)<=bound+1e-10));
    else assert.ok(c.maxAction<=bound+1e-10);
  }
}
assert.throws(()=>engine.run("finance",.99,.8,43));
assert.throws(()=>engine.run("rotor",.6,0,43));
assert.ok(Math.abs(engine.forecast(0,0,1.5,.5,1.5)-1.5)<1e-12);
console.log("Verified 24 scenarios, replay determinism, stable intensity inputs and hard limits.");
