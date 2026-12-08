/* Deterministic toy model for the public playground; not the production benchmark. */
(function (root) {
  "use strict";
  const DT=.25, T=12, DECAY=1.65, COUNT=Math.round(T/DT), MODES=[.65,1.5];
  const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
  function random(seed){
    let a=seed>>>0;
    return ()=>{
      a=(a+0x6D2B79F5)>>>0;let t=a;
      t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);
      return (((t^(t>>>14))>>>0)+.5)/4294967296;
    };
  }
  const normal=r=>Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());
  function tape(ratio,seed,mode){
    const r=random(seed), events=[];
    let t=0,z=0;
    while(t<T){
      const rate=MODES[mode]+z;
      const dt=-Math.log(r())/rate;
      t+=dt; z*=Math.exp(-DECAY*dt);
      if(t>=T)break;
      if(r()*rate<=MODES[mode]+z){
        events.push({t, sign:r()<.72 ? 1 : -1});
        z+=ratio*DECAY;
      }
    }
    return events;
  }
  function forecast(z,ratio,mu,a,b){
    const k=DECAY*(1-ratio), mean=mu/(1-ratio), v=mu+z-mean;
    return mean*(b-a) + v*Math.exp(-k*a)*(-Math.expm1(-k*(b-a)))/k;
  }
  function sample(ratio,seed,track){
    const r=random(seed^0x2f3822f), pfR=random(seed^0x37fca28), trueMode=Number(seed%3!==0);
    const jitter=.44, process=.15, d=.7, N=128;
    const shock=(mode,sign)=>sign*(mode?.26:.11);
    const events=tape(ratio,seed,trueMode);
    const rows=[{t:0,truth:0,kf:0,pf:0,mu:.5*(MODES[0]+MODES[1]),z:0,intensity:MODES[trueMode],intensityEstimated:.5*(MODES[0]+MODES[1])}];
    let pn=0,z=0,t=0,truth=0,kf=0,vkf=.08;
    let modes=Array.from({length:N},(_,i)=>i%2), x=Array.from({length:N},()=>Math.sqrt(.08)*normal(pfR));
    let lw=Array(N).fill(-Math.log(N)), mean=0;
    function evidence(next,e){
      const dt=next-t, ex=Math.exp(-d*dt), varStep=process*process*(-Math.expm1(-2*d*dt))/(2*d);
      const dz=Math.exp(-DECAY*dt), oldZ=z; z*=dz;
      truth=truth*ex+Math.sqrt(varStep)*normal(r);
      kf*=ex;vkf=ex*ex*vkf+varStep;
      let y=null;
      if(e){
        truth+=shock(trueMode,e.sign); kf+=shock(0,e.sign); y=truth+jitter*normal(r);
        const g=vkf/(vkf+jitter*jitter);kf+=g*(y-kf);vkf=(1-g)*vkf;
      }
      let logMax=-Infinity;
      const areaZ=oldZ*(-Math.expm1(-DECAY*dt))/DECAY;
      for(let j=0;j<N;j++){
        x[j]=x[j]*ex+Math.sqrt(varStep)*normal(pfR);
        lw[j]-=MODES[modes[j]]*dt+areaZ;
        if(e){
          x[j]+=shock(modes[j],e.sign);
          lw[j]+=Math.log(MODES[modes[j]]+z)-.5*((y-x[j])/jitter)**2;
        }
        logMax=Math.max(logMax,lw[j]);
      }
      let sum=0,p2=0;mean=0;let mu=0;
      const w=lw.map(v=>Math.exp(v-logMax));
      sum=w.reduce((a,b)=>a+b,0);
      for(let j=0;j<N;j++){
        w[j]/=sum; lw[j]=Math.log(w[j]); p2+=w[j]*w[j];
        mean+=w[j]*x[j];mu+=w[j]*MODES[modes[j]];
      }
      if(e){
        z+=ratio*DECAY;
        if(1/p2<N/2){
          let j=0,c=w[0];const u=pfR()/N,newX=[],newMode=[];
          for(let k=0;k<N;k++){
            while(j<N-1 && c<u+k/N)c+=w[++j];
            newX.push(x[j]);newMode.push(modes[j]);
          }
          x=newX;modes=newMode;lw.fill(-Math.log(N));
        }
      }
      t=next;return mu;
    }
    for(let k=1;k<=COUNT;k++){
      const end=k*DT;
      while(pn<events.length&&events[pn].t<end){const e=events[pn++];evidence(e.t,e);}
      const mu=evidence(end,null);
      rows.push({t,truth,kf,pf:mean,mu,z,intensity:MODES[trueMode]+z,intensityEstimated:mu+z});
    }
    return {events,rows,track};
  }
  function decision(x,row,ratio,bound,track,aware){
    const finance=track==="finance", cap=finance?bound:4, maxU=finance?1.2:bound;
    const A=finance?1:Math.exp(-.75*DT), B=finance?DT:(1-A)/.75;
    const nb=51,dx=2*cap/(nb-1), nx=i=>-cap+i*dx, horizon=9, tests=14;
    const target=finance?.38:0, terminal=finance?1.25:1.5;
    const qPenalty=finance?.42:1.45, uPenalty=finance?.16:.25;
    const interp=(v,x)=>{
      const pos=clamp((x+cap)/dx,0,nb-1), i=Math.min(nb-2,Math.floor(pos));
      return v[i]+(pos-i)*(v[i+1]-v[i]);
    };
    let v=Array.from({length:nb},(_,i)=>terminal*(nx(i)-target)**2);
    let bestAction=0;
    for(let k=horizon-1;k>=0;k--){
      const a=k*DT,b=(k+1)*DT;
      const expected=aware?forecast(row.z,ratio,row.mu,a,b):.5*(MODES[0]+MODES[1])/(1-ratio)*DT;
      const pulse=finance?0:.21*.44*expected*Math.exp(-.75*.5*DT);
      const future=(s,write)=>{
        const low=finance?Math.max(-maxU,(-cap-A*s-pulse)/B):-maxU;
        const high=finance?Math.min(maxU,(cap-A*s-pulse)/B):maxU;
        let best=Infinity,uStar=0;
        for(let j=0;j<=tests;j++){
          const u=low+(high-low)*j/tests, ns=A*s+B*u+pulse;
          const cost=DT*(qPenalty*(s-target)**2+uPenalty*u*u)+(finance?.42*expected*s:0)+interp(v,ns);
          if(cost<best){best=cost;uStar=u;}
        }
        if(write)bestAction=uStar;
        return best;
      };
      if(k===0)future(x,true);
      else v=Array.from({length:nb},(_,i)=>future(nx(i),false));
    }
    return bestAction;
  }
  function control(run,ratio,bound,track,aware){
    const finance=track==="finance", A=finance?1:Math.exp(-.75*DT), B=finance?DT:(1-A)/.75;
    const target=finance?.38:0;
    let x=finance?Math.min(.58,bound):.38,cost=0,maxAction=0,j=0;
    const rows=[{t:0,x,u:0,cost}];
    for(let k=0;k<COUNT;k++){
      const row=run.rows[k], end=(k+1)*DT;
      const u=decision(x,row,ratio,bound,track,aware);maxAction=Math.max(maxAction,Math.abs(u));
      let count=0,jump=0;
      while(j<run.events.length && run.events[j].t<end){
        const e=run.events[j++];count++;
        jump+=e.sign*.21*Math.exp(-.75*(end-e.t));
      }
      cost+=DT*((finance?.42:1.45)*(x-target)**2+(finance?.16:.25)*u*u)+(finance?.42*count*x:0);
      x=A*x+B*u+(finance?0:jump);
      if(finance && Math.abs(x)>bound+1e-10)throw Error("inventory feasibility");
      if(finance)x=clamp(x,-bound,bound); // suppress floating-point overshoot only
      rows.push({t:end,x,u,cost});
    }
    cost+=(finance?1.25:1.5)*(x-target)**2;rows[rows.length-1].cost=cost;
    return {rows,cost,maxAction};
  }
  function run(track,ratio,bound,seed){
    if(!["finance","rotor"].includes(track)||!Number.isFinite(ratio)||ratio<.05||ratio>.87||
       !Number.isFinite(bound)||bound<.30||bound>1.6||!Number.isSafeInteger(seed))throw Error("unsupported input");
    const f=sample(ratio,seed,track);
    const score=key=>Math.sqrt(f.rows.slice(1).reduce((a,r)=>a+(r[key]-r.truth)**2,0)/COUNT);
    return {...f,nominal:control(f,ratio,bound,track,false),aware:control(f,ratio,bound,track,true),
      rmse:{kf:score("kf"),pf:score("pf")},ratio,bound,seed};
  }
  const api={run,forecast,T,DT};
  if(typeof module==="object"&&module.exports)module.exports=api;
  else root.BurstEngine=api;
})(typeof globalThis==="object"?globalThis:this);
