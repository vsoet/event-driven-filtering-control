(() => {
  "use strict";
  const el=id=>document.getElementById(id), LABELS={finance:["Inventory","Execution rate"],rotor:["Rotor state","Applied torque"]};
  const colors={truth:"#263d55",kf:"#915d17",pf:"#267961",nominal:"#315f97",aware:"#267961"};
  const inputs=["track","exc","bound"], clock=el("time");
  let run,seed=43,timer=null,schedule=null;
  function graph(id,rows,series,k,opts={}){
    const svg=el(id),w=620,h=215, l=44,r=608,t=12,b=163;
    const xx=s=>l+(r-l)*s/12, extent=series.flatMap(s=>rows.map(row=>row[s.key]));
    let ymin=Math.min(0,...extent,...(opts.lines||[])), ymax=Math.max(0,...extent,...(opts.lines||[]));
    if(ymax===ymin){ymax+=.5;ymin-=.5;}
    const pad=(ymax-ymin)*.1;ymax+=pad;ymin-=pad;
    const yy=v=>b-(b-t)*(v-ymin)/(ymax-ymin);
    let htm='<title>'+opts.title+'</title>';
    for(let j=0;j<=4;j++){
      const v=ymin+(ymax-ymin)*j/4,y=yy(v);
      htm+='<path d="M'+l+' '+y+' H'+r+'" stroke="#dce7f0"/><text x="'+(l-6)+'" y="'+(y+4)+'" text-anchor="end" fill="#466177" font-size="12">'+v.toFixed(1)+'</text>';
    }
    for(let s=0;s<=12;s+=3)htm+='<text x="'+xx(s)+'" y="182" text-anchor="middle" fill="#466177" font-size="12">'+s+'s</text>';
    if(opts.events)for(const e of opts.events)if(e.t<=rows[k].t)htm+='<path d="M'+xx(e.t)+' 140v23" stroke="#976020" stroke-opacity=".5"/>';
    for(const v of opts.lines||[])htm+='<path d="M'+l+' '+yy(v)+'H'+r+'" stroke="#77684c" stroke-dasharray="4 4"/>';
    for(const s of series){
      const pts=rows.slice(0,k+1).map(row=>xx(row.t).toFixed(2)+','+yy(row[s.key]).toFixed(2)).join(' ');
      htm+='<polyline points="'+pts+'" fill="none" stroke="'+s.color+'" stroke-width="2.6" '+(s.dashed?'stroke-dasharray="6 4"':'')+'/>';
      htm+='<circle cx="'+xx(rows[k].t)+'" cy="'+yy(rows[k][s.key])+'" r="3.6" fill="'+s.color+'"/>';
    }
    for(let m=0;m<series.length;m++){
      const s=series[m],x=l+m*167;
      htm+='<path d="M'+x+' 202h18" stroke="'+s.color+'" stroke-width="2.5" '+(s.dashed?'stroke-dasharray="6 4"':'')+'/><text x="'+(x+24)+'" y="207" fill="#354c62" font-size="13">'+s.name+'</text>';
    }
    svg.innerHTML=htm;
  }
  const show=(key,name,dashed=false)=>({key,name,dashed,color:colors[key]});
  function draw(){
    if(!run)return;
    const k=Number(clock.value), tr=run.track, finance=tr==="finance";
    el("time-value").value=(k*BurstEngine.DT).toFixed(2)+" s";
    graph("clock-chart",run.rows,[{key:"intensity",name:"True rate",color:colors.truth},{key:"intensityEstimated",name:"PF rate",color:colors.pf,dashed:true}],k,{title:"Event clock",events:run.events});
    graph("filter-chart",run.rows,[show("truth","Latent truth"),show("kf","Kalman",true),show("pf","Particle")],k,{title:"Event-time estimates"});
    const states=run.nominal.rows.map((n,i)=>({t:n.t,nominal:n.x,aware:run.aware.rows[i].x}));
    const actions=run.nominal.rows.map((n,i)=>({t:n.t,nominal:n.u,aware:run.aware.rows[i].u}));
    graph("state-chart",states,[show("nominal","Nominal MPC"),show("aware","Aware MPC",true)],k,{title:LABELS[tr][0],lines:finance?[-run.bound,run.bound]:[]});
    graph("action-chart",actions,[show("nominal","Nominal MPC"),show("aware","Aware MPC",true)],k,{title:LABELS[tr][1],lines:finance?[-1.2,1.2]:[-run.bound,run.bound]});
  }
  function pause(){
    if(timer!==null)clearInterval(timer);timer=null;el("play").textContent="Play replay";
  }
  function compute(){
    pause();
    const tr=el("track").value, ratio=Number(el("exc").value), bound=Number(el("bound").value), finance=tr==="finance";
    el("exc-value").textContent=ratio.toFixed(2);
    el("bound-label").textContent=finance?"Inventory cap":"Torque limit";
    el("bound-value").textContent="±"+bound.toFixed(2);
    el("mode-note").textContent=finance?"Synthetic inventory cost; no exchange orders or trades.":"Damped bench model; no hardware connection.";
    el("state-title").textContent=LABELS[tr][0];el("action-title").textContent=LABELS[tr][1];
    el("state-note").textContent=finance?"Dashed horizontal lines mark the hard inventory cap.":"The policies face the same pulse times and sizes.";
    run=BurstEngine.run(tr,ratio,bound,seed);
    el("events").textContent=run.events.length;
    el("rmse").textContent=run.rmse.kf.toFixed(3)+" / "+run.rmse.pf.toFixed(3);
    el("cost").textContent=run.nominal.cost.toFixed(2)+" / "+run.aware.cost.toFixed(2);
    el("seed-label").textContent="Seed "+seed+" · full-episode metrics";
    el("run-status").textContent="Simulation updated: "+run.events.length+" events.";
    draw();
  }
  for(const id of inputs)el(id).addEventListener("input",()=>{
    if(schedule!==null)cancelAnimationFrame(schedule);
    schedule=requestAnimationFrame(()=>{schedule=null;compute();});
  });
  clock.addEventListener("input",()=>{pause();draw();});
  el("play").addEventListener("click",()=>{
    if(timer!==null){pause();return;}
    if(Number(clock.value)===48)clock.value=0;
    el("play").textContent="Pause";
    draw();
    timer=setInterval(()=>{
      if(Number(clock.value)>=48){pause();return;}
      clock.value=Number(clock.value)+1;draw();
    },125);
  });
  el("seed").addEventListener("click",()=>{seed++;clock.value=48;compute();});
  el("reset").addEventListener("click",()=>{seed=43;el("track").value="finance";el("exc").value=.68;el("bound").value=.80;clock.value=48;compute();});
  compute();
})();
