function audit510(read) {
  const hosts=['gs','nerf'], tags='AOZLDSJN'.split(''), seed=[1,1001];
  const frames='0004 0016 0028 0041 0054 0066 0078 0091 0104 0116 0128 0141 0154 0166 0178 0191'.split(' ');
  const groups=[0,90,180,270], metrics=['psnr','fg_srgb_psnr','fg_srgb_psnr_raw','fg_srgb_mae','ssim','lpips','wall_s'];
  const mean=x=>x.reduce((a,b)=>a+b,0)/x.length, sub=(x,y)=>x.map((v,i)=>v-y[i]), arr=(keys,f)=>Object.fromEntries(keys.map(k=>[k,f(k)]));
  const ok=(b,m)=>{if(!b)throw Error(m)}, near=(a,b,m)=>ok(Math.abs(a-b)<1e-10,m+' '+a+' '+b);
  const summ=x=>({mean:mean(x),pos:x.filter(v=>v>0).length,groups:groups.map((g,i)=>mean(x.slice(4*i,4*i+4))),values:x});
  const base='results/head_direction_59/', old='results/head_cross_57/';
  const scores=read(base+'scores59.json'),cal=read(base+'calib59.json'),lock=read(base+'lights.lock.json');
  let n=0,tests=0;
  const out=arr(hosts,h=>{
    const d=arr(tags,t=>read(base+'eval/'+h+'_'+t+'256.json'));
    const pc=arr(['A','M','O'],t=>read(old+'eval/'+h+'_'+t+'.json'));
    const av=(tbl,t,m)=>frames.map(f=>mean(seed.map(s=>tbl[t].frames[f].seeds[s][m])));
    const diff=(a,b,m='psnr')=>sub(av(d,a,m),av(d,b,m));
    for(const t of tags){
      const rec=d[t],k=h+t;
      ok(rec.light===t+'256'&&rec.filter==='box'&&rec.denoise==='optix_plain_no_gbuffer'&&rec.primal_spp_mult===1&&rec.power_of_two===false&&rec.spp_per_batch===64,k+' protocol');
      for (const s of seed)ok(rec.seed_sequences[s].join()===[s,s+1,s+2,s+3].join(),k+' sequence');
      ok(rec.host===h&&rec.spp===256&&Object.keys(rec.frames).length===16&&rec.eval_use_mask&&rec.seeds.join()==seed.join(),k);
      for(const [i,f] of frames.entries()){
        const row=rec.frames[f];ok(row.group===groups[Math.floor(i/4)]&&Object.keys(row.seeds).length===2,k+f);
        for(const s of seed){
          const v=row.seeds[s];ok(!v.error&&!v.stats?.desync&&!v.stats?.mismatch&&v.wall_s>0,k+' status');ok(metrics.every(m=>Number.isFinite(v[m])),k+f+s);
          if('JSD'.includes(t))ok(v.nerf_queries===0&&v.stats.shell_dir_key===lock.lights[t].coeff_key,k+' binding');
          if('AO'.includes(t))for(const m of metrics.slice(0,6))near(v[m],pc[t].frames[f].seeds[s][m],k+' 57 '+m);
          n++;
        }
      }
      for(const m of metrics)near(mean(av(d,t,m)),scores[h].means[t+'256'][m],k+m);
    }
    for(const name of Object.keys(scores[h]).filter(k=>/^[AOZLDSJN]-[AOZLDSJN]$/.test(k))){
      const [a,b]=name.split('-'),ref=scores[h][name];
      for(const m of metrics)near(mean(diff(a,b,m)),ref.mean[m],name+m);
      diff(a,b).forEach((v,i)=>{near(v,ref.frame_db[frames[i]],name+frames[i]);tests++});
    }
    const ratios=arr(groups,g=>{const z=cal.internal_transfer[h].groups[g+'.0'];return z.J.energy_ratio_to_A.map((v,i)=>v/z.S.energy_ratio_to_A[i]-1)});
    const lp=diff('J','A','lpips');
    const per=arr(['J-S','J-A','J-O','J-N','O-A','N-O','N-J','O-J','J-D'],pair=>arr(metrics.slice(0,6),m=>summ(diff(pair[0],pair[2],m))));
    for(const p of ['N-M','M-O'])per[p]=arr(metrics.slice(0,6),m=>summ(sub(p==='N-M'?av(d,'N',m):av(pc,'M',m),p==='N-M'?av(pc,'M',m):av(d,'O',m))));
    return {per,ratios,lpSeed:seed.map(s=>mean(frames.map(f=>d.J.frames[f].seeds[s].lpips-d.A.frames[f].seeds[s].lpips))),looLP:lp.map((_,i)=>mean(lp.filter((_,k)=>i!==k))),time:mean(av(d,'N','wall_s'))/mean(av(d,'J','wall_s'))};
  });
  const hostDiff=arr(Object.keys(out.gs.per),k=>summ(sub(out.nerf.per[k].psnr.values,out.gs.per[k].psnr.values)));
  const q=cal.main_calibration.json_summary.q_main.flat();
  const refs={'J-S':[.6417134404,.25618398],'J-A':[1.592243,1.878385],'N-O':[-2.211333,2.831905],'N-M':[-2.269243,2.785766]};
  for (const [k,v] of Object.entries(refs)) hosts.forEach((h,i)=>ok(Math.abs(out[h].per[k].psnr.mean-v[i])<1e-6,k+' reference'));
  ok(n===512&&tests===512,'counts');
  const fit=arr(['D','S','J'],k=>{
    const x=lock.lights[k].C.flat();
    const energy=[0,1,2].map(c=>q.reduce((sum,w,i)=>sum+w*x[i][c],0));
    energy.forEach((v,c)=>near(v,cal.constraints_main[k].E_A[c],k+' energy'));
    return {energy,zeros:x.flat().filter(v=>v<=1e-8).length,maxCount:[0,1,2].map(c=>x.filter(row=>Math.abs(row[c]-lock.lights.J.C.reduce((v,rows)=>Math.max(v,...rows.map(x=>x[c])),0))<1e-6).length)};
  });
  return {frames,n,tests,fit,out,hostDiff};
}

function exactCI(values) {
  if (values.length!==16||!values.every(Number.isFinite)) throw Error('16 finite frame scores required');
  const draw=g=>{
    let x=[0];
    for(let i=0;i<4;i++)x=x.flatMap(v=>values.slice(4*g,4*g+4).map(w=>w+v));
    return x;
  };
  const pair=(a,b)=>a.flatMap(x=>b.map(y=>x+y)).sort((x,y)=>x-y);
  const A=pair(draw(0),draw(1)), B=pair(draw(2),draw(3));
  function q(p) {
    let lo=A[0]+B[0], hi=A[A.length-1]+B[B.length-1];
    const rank=Math.ceil(p*A.length*B.length);
    for(let i=0;i<56;i++){
      const mid=lo+(hi-lo)/2;if(mid===lo||mid===hi)break;
      let count=0,j=B.length;
      for(const a of A){while(j&&a+B[j-1]>mid)j--;count+=j}
      if(count>=rank)hi=mid;else lo=mid;
    }
    return hi/16;
  }
  return [q(.025),q(.975)];
}

function factors510(z) {
  const {O,M,ME,MC,N,J,JE,JC,JEC}=z;
  if(![O,M,ME,MC,N,J,JE,JC,JEC].every(Number.isFinite))throw Error('missing value');
  function split(a,b,c,d,k){
    return {[k+'E0']:b-a,[k+'E1']:d-c,[k+'C0']:c-a,[k+'C1']:d-b,
      [k+'E']:(b-a+d-c)/2,[k+'C']:(c-a+d-b)/2,[k+'Int']:d-b-c+a};
  }
  const x=split(M,ME,MC,N,'m'), y=split(J,JE,JC,JEC,'j');
  const out={...x,...y,inCam:M-O,outside:N-M,net:N-O,insideLast:N-JEC,netJ:N-J,
    dE:y.jE-x.mE,dC:y.jC-x.mC,domM:x.mE-x.mC,domJ:y.jE-y.jC};
  for(const k of ['A','S','D','J','N']) if(z.Q!==undefined)out['Q-'+k]=z.Q-z[k];
  if(!Object.values(out).every(Number.isFinite)||Math.abs(out.net-out.inCam-x.mE-x.mC)>1e-9||
     Math.abs(out.netJ-out.insideLast-y.jE-y.jC)>1e-9)throw Error('closure');
  return out;
}
function score510(read,ci=exactCI,core=false) {
  const base=read('results/head_direction_59/eval/gs_A256.json');
  const frames=Object.keys(base.frames).sort(), hosts=['gs','nerf'];
  if(frames.length!==16)throw Error('frames');
  const met=['psnr','fg_srgb_psnr','fg_srgb_psnr_raw','fg_srgb_mae','ssim','lpips'];
  const tags='A O N D S J M ME MC JE JC JEC Q'.split(' ');
  if(core)tags.pop();
  const obj=(keys,f)=>Object.fromEntries(keys.map(k=>[k,f(k)]));
  const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
  const rows=obj(hosts,h=>{
    const ev=obj(tags,k=>{
      const d=read('results/head_coverage_510/eval/'+h+'_'+k+'256.json');
      if(d.host!==h||d.light!==k+'256'||d.mode!=='eval'||d.filter!=='box'||d.spp!==256||
        d.spp_per_batch!==64||d.power_of_two!==false||d.primal_spp_mult!==1||
        d.denoise!=='optix_plain_no_gbuffer'||d.eval_use_mask!==true||
        d.seeds.join()!=='1,1001'||Object.keys(d.frames).sort().join()!==frames.join())throw Error(h+k+' protocol');
      for (const s of [1,1001]) if(d.seed_sequences[s].join()!==[s,s+1,s+2,s+3].join())throw Error('seeds');
      return d;
    });
    return frames.flatMap((f,i)=>[1,1001].map(s=>{
      const v=obj(tags,k=>{
        const r=ev[k].frames[f],t=r.seeds[s];
        if(r.file!==f||r.group!==90*Math.floor(i/4)||Object.keys(r.seeds).length!==2||!t||t.error||
           t.stats?.mismatch||t.stats?.desync||!met.every(m=>Number.isFinite(t[m]))||
           !(t.wall_s>0)||(['Q','S','D','J'].includes(k)&&t.nerf_queries!==0))throw Error(h+k+f+' record');
        return t;
      });
      return obj(met,m=>factors510(obj(tags,k=>v[k][m])));
    }));
  });
  const keys=Object.keys(rows.gs[0].psnr);
  return obj([...hosts,'nerfMinusGs'],h=>obj(keys,k=>obj(met,m=>{
    const a=rows.gs.map((g,i)=>h==='nerfMinusGs'?rows.nerf[i][m][k]-g[m][k]:rows[h][i][m][k]);
    const y=frames.map((_,i)=>(a[2*i]+a[2*i+1])/2);
    return {mean:mean(y),positive:y.filter(v=>v>0).length,byFrame:obj(frames,f=>y[frames.indexOf(f)]),
      bySeed:[0,1].map(i=>mean(a.filter((_,j)=>j%2===i))),
      byGroup:[0,4,8,12].map(i=>mean(y.slice(i,i+4))),
      ci:m==='psnr'||(m==='lpips'&&k==='Q-A')?ci(y):null};
  })));
}

function tests510(read){
  const ok=x=>{if(!x)throw Error('self-test')};
  const x=factors510({O:1,M:2,ME:5,MC:4,N:9,J:3,JE:5,JC:4,JEC:6});
  ok(x.mE===4&&x.mC===3&&x.mInt===2&&x.jE===2&&x.jC===1&&x.jInt===0&&x.insideLast===3);
  const v=exactCI(Array.from({length:16},(_,i)=>i===0?16:0));
  ok(Math.abs(v[0])<1e-12&&v[1]===3);
  let caught=0;
  for(const i of [0,1,2,3]){
    try{audit510(p=>{
      const d=read(p);
      if(p.endsWith('/gs_J256.json')){
        const r=d.frames['0004'].seeds['1'];
        if(i===0)r.psnr+=.001;
        if(i===1)r.nerf_queries++;
        if(i===2)d.spp_per_batch=32;
        if(i===3)delete d.frames['0104'];
      }
      return d;
    })}catch(e){caught++}
  }
  ok(caught===4);
  const fake=p=>{
    const m=p.match(/(gs|nerf)_([A-Z]+)256.json$/);
    if(!m)return read(p);
    const k=m[2],d=read('results/head_direction_59/eval/'+m[1]+'_J256.json');
    d.light=k+'256';
    for(const f of Object.values(d.frames))for(const t of Object.values(f.seeds)){
      t.psnr+=({M:1,ME:4,MC:3,N:8,JE:2,JC:1,JEC:3,Q:1}[k]||0)*(m[1]==='gs'?1:2);
    }
    return d;
  };
  const r=score510(fake,()=>null);
  ok(r.nerfMinusGs.mE.psnr.mean===4&&r.gs.mC.psnr.mean===3&&r.nerf.jInt.psnr.mean===0&&r.gs['Q-A'].psnr.mean===1);
  const c=score510(fake,()=>null,true);
  ok(!c.gs['Q-A']&&c.nerfMinusGs.domM.psnr.mean===1);
  return 'OK';
}

function main510(read,mode) {
  const a=audit510(read);
  if(mode==='test')return tests510(read);
  if(mode==='core')return score510(read,exactCI,true);
  if(mode==='score')return score510(read);
  if(mode!=='audit')throw Error('audit | test | core | score');
  for(const k of ['N-O','M-O','N-M','N-J','O-J'])a.hostDiff[k].ci=exactCI(a.hostDiff[k].values);
  for(const h of ['gs','nerf']){
    const p=a.out[h].per;
    for(const k of ['J-A','J-S','N-M','N-O','O-J'])p[k].psnr.ci=exactCI(p[k].psnr.values);
    p['J-A'].lpips.ci=exactCI(p['J-A'].lpips.values);
  }
  return a;
}
const fs=require('node:fs');
const result=main510(p=>JSON.parse(fs.readFileSync(p,'utf8').replace(/^\uFEFF/,'')),process.argv[2]||'audit');
if(process.argv[3])fs.writeFileSync(process.argv[3],JSON.stringify(result,null,2)+'\n',{flag:'wx'});
else console.log(JSON.stringify(result,null,2));
