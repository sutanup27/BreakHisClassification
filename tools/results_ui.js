'use strict';
const data=JSON.parse(document.getElementById('data').textContent),all=data.records;
const $=id=>document.getElementById(id);
const esc=x=>String(x??'Not recorded').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num=x=>typeof x==='number'&&Number.isFinite(x);
const pct=(x,rate=false)=>num(x)?(x*(rate?100:1)).toFixed(2)+'%':'Not recorded';
const pretty=x=>String(x).replace(/_/g,' ').replace(/\b\w/g,c=>c.toUpperCase());
const unique=rows=>new Set(rows.map(x=>x.run)).size;
let selected=null,visible=[];
const modelKey=r=>r.model_label;
const models=[...new Set(all.map(modelKey))].sort();
$('model').innerHTML=models.map(m=>`<option value="${esc(m)}">${esc(m)}</option>`).join('')+'<option value="all">All models</option>';
if(models.includes('VGG'))$('model').value='VGG';
$('summary').innerHTML=[['Research experiments',unique(all),'Completed recipes and controls'],['Models',new Set(all.map(r=>r.model_label)).size,'Architecture families'],['Evaluation reports',all.length,'Before/after recovery are separate measurements'],['Evaluation split','Validation','Final test conclusions remain pending']].map(([l,n,s])=>`<div class="card"><div class="label">${l}</div><div class="number">${n}</div><div class="subtle">${s}</div></div>`).join('');

function latency(r,device){const list=[r.metrics,r.gpu_metrics].filter(Boolean);return list.find(m=>String(m.benchmark?.runtime?.device||'').startsWith(device))?.benchmark?.latency_ms?.median;}
function ms(value){return num(value)?value.toFixed(2)+' ms':'Not recorded';}
function table(headers,rows){return `<div class="scroll"><table><thead><tr>${headers.map(x=>`<th>${esc(x)}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(x=>`<td>${x}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;}
function format(value,path=''){
 if(value===null||value===undefined)return '<span class="subtle">Not recorded / unavailable</span>';
 if(typeof value==='boolean')return value?'Yes':'No';
 if(!num(value))return esc(value);
 const key=path.split('.').at(-1);
 if(['precision','recall','f1','sensitivity','specificity','balanced_accuracy','parameter_sparsity'].includes(key))return pct(value,true);
 if(key==='accuracy'||key.endsWith('_percent'))return pct(value);
 if(key.endsWith('_bytes'))return `${(value/1048576).toFixed(2)} MiB <span class="subtle">(${value.toLocaleString('en-US')} bytes)</span>`;
 if(path.includes('latency_ms.')||key==='amortized_ms_per_image')return ms(value);
 if(key.endsWith('_seconds')||key==='seconds'||key==='training_seconds'||key==='validation_seconds')return value.toFixed(3)+' s';
 return esc(Number.isInteger(value)?value.toLocaleString('en-US'):Number(value.toPrecision(9)));
}
function fields(value,path=''){
 if(value===null||typeof value!=='object')return `<div>${format(value,path)}</div>`;
 const rows=[],nested=[];
 for(const [key,item] of Object.entries(value)){
  const here=path?path+'.'+key:key;
  if(item!==null&&typeof item==='object'){
   if(Array.isArray(item))nested.push(`<details><summary>${esc(pretty(key))} (${item.length} entries)</summary>${item.some(x=>x!==null&&typeof x==='object')?item.map((x,i)=>`<details><summary>Entry ${i+1}</summary>${fields(x,here+'.'+i)}</details>`).join(''):`<pre>${esc(JSON.stringify(item,null,2))}</pre>`}</details>`);
   else nested.push(`<details><summary>${esc(pretty(key))}</summary>${fields(item,here)}</details>`);
  }else rows.push([`<span title="${esc(here)}">${esc(pretty(key))}</span>`,format(item,here)]);
 }
 return (rows.length?table(['Recorded field','Value'],rows):'')+nested.join('');
}
function classification(value,title){
 if(!value)return `<section class="panel"><h3>${esc(title)}</h3><p>Not recorded.</p></section>`;
 const summary=['samples','accuracy','balanced_accuracy','sensitivity','specificity','loss'].filter(k=>k in value).map(k=>[esc(pretty(k)),format(value[k],k)]);
 const scores=[];
 for(const [name,row] of Object.entries(value.per_class||{}))scores.push([esc(name),pct(row.precision,true),pct(row.recall,true),pct(row.f1,true),format(row.support,'support')]);
 for(const name of ['macro','weighted'])if(value[name]){const row=value[name];scores.push([esc(pretty(name)+' average'),pct(row.precision,true),pct(row.recall,true),pct(row.f1,true),'--']);}
 let confusion='';
 if(Array.isArray(value.confusion_matrix))confusion='<h4>Confusion matrix</h4><p class="subtle">Rows: true class. Columns: predicted class.</p>'+table(['True / predicted',...(value.classes||[])],value.confusion_matrix.map((row,i)=>[esc(value.classes?.[i]??i),...row.map(x=>format(x))]));
 return `<section class="panel"><h3>${esc(title)}</h3>${table(['Metric','Value'],summary)}${scores.length?'<h4>Per-class and averaged scores</h4>'+table(['Class / average','Precision','Recall','F1','Support'],scores):''}${confusion}<details><summary>All fields, group results and aggregation details</summary>${fields(value,title)}</details></section>`;
}
function bundle(r){return {display_name:r.display_name,readable_id:r.readable_id,original_run_id:r.run,role:r.role,phase:r.phase,split:r.split,metrics:r.metrics,gpu_profile:r.gpu_metrics,configuration:r.config,history:r.history,resource_measurements:r.resources,baseline_budget:r.baseline_budget,study_job:r.study_job,study_cost:r.study_cost};}
function download(name,text,type){const url=URL.createObjectURL(new Blob([text],{type})),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),500);}

function render(){
 const query=$('search').value.toLowerCase();
 visible=all.filter(r=>($('model').value==='all'||modelKey(r)===$('model').value)&&($('phase').value==='all'||r.phase===$('phase').value)&&[r.run,r.display_name,r.readable_id,r.recipe_label].join(' ').toLowerCase().includes(query));
 $('table-title').textContent=($('model').value==='all'?'All models':$('model').value)+' — experiments and results';
 $('model-count').textContent=unique(visible)+' experiments · '+visible.length+' evaluation reports matching the filters';
 if(!visible.some(r=>r.id===selected))selected=visible[0]?.id;
 $('rows').innerHTML=visible.map(r=>`<tr data-id="${esc(r.id)}" tabindex="0" class="${r.id===selected?'selected':''}" aria-label="Inspect ${esc(r.display_name)}"><td><b>${esc(r.experiment_label)}</b><small>${esc(r.magnification==='all'?'Pooled magnifications':r.magnification)} / seed ${esc(r.seed)}</small><small>${esc(r.recipe_label)}</small><small>Run: ${esc(r.run)}</small></td><td><span class="badge">${esc(r.stage_label)}</span><small>${esc(r.phase)} / ${esc(r.split)}</small></td><td><b>${esc(r.role_label)}</b><small>Saved role: ${esc(r.role)}</small></td><td>${pct(r.accuracy)}</td><td>${pct(r.group_balanced,true)}</td><td>${ms(latency(r,'cpu'))}</td><td>${ms(latency(r,'cuda'))}</td></tr>`).join('');
 $('empty').hidden=visible.length>0;
 for(const row of $('rows').querySelectorAll('tr')){const pick=()=>{selected=row.dataset.id;render()};row.onclick=pick;row.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();pick()}};}
 detail(visible.find(r=>r.id===selected));
}
function detail(r){
 if(!r){$('detail').innerHTML='';return;}
 const metric=r.metrics;
 const bar=(label,value,rate=false,color='#175ce5')=>{const v=num(value)?value*(rate?100:1):null;return `<div class="barline"><span>${label}</span><div class="track"><div class="fill" style="width:${v===null?0:Math.min(100,Math.max(0,v))}%;background:${color}"></div></div><b>${pct(value,rate)}</b></div>`;};
 const history=r.history;let chart='<p class="subtle">No child fitting history recorded. A reference role may inherit parent weights.</p>';
 if(history.length){
  const lines=[['Training loss','training_loss','#175ce5'],['Validation loss','validation_loss','#dc8b35']];
  const vals=history.flatMap(h=>lines.map(l=>h[l[1]])).filter(num),max=Math.max(...vals,.01);
  chart=`<svg class="spark" viewBox="0 0 600 160" role="img" aria-label="Child training and validation loss by committed epoch"><path d="M30 10V135H580" stroke="#dfe6ee" fill="none"/>${lines.map(([label,key,color])=>{const points=history.map((h,i)=>num(h[key])?[30+i*550/Math.max(1,history.length-1),130-h[key]/max*110]:null).filter(Boolean);return `<polyline points="${points.map(p=>p.join(',')).join(' ')}" fill="none" stroke="${color}" stroke-width="2"/>`+points.map(([x,y])=>`<circle cx="${x}" cy="${y}" r="3" fill="${color}"><title>${label}</title></circle>`).join('');}).join('')}<text x="30" y="155" font-size="11" fill="#627488">Committed child fitting epochs: ${history.length}</text></svg><div class="legend"><span style="color:#175ce5">Training loss</span><span style="color:#dc8b35">Validation loss</span></div>`;
 }
 const epochKeys=[...new Set(history.flatMap(x=>Object.keys(x)))];
 const historyTable=history.length?table(epochKeys.map(pretty),history.map(row=>epochKeys.map(key=>format(row[key],key)))):'';
 const perf=[metric,r.gpu_metrics].filter(Boolean).map(m=>`<section class="panel"><h3>${esc(String(m.benchmark?.runtime?.device||'Unknown device').startsWith('cuda')?'GPU':'CPU')} inference measurements</h3><p class="subtle">This exact checkpoint and split. Resident forward timing excludes loading and preprocessing.</p>${fields(m.benchmark||{},'benchmark')}${m===r.gpu_metrics?'<details><summary>All GPU-profile metrics and attribution</summary>'+fields(m,'gpu_profile')+'</details>':''}</section>`).join('');
 const gpuMissing=!r.gpu_metrics&&!String(metric.benchmark?.runtime?.device||'').startsWith('cuda')?'<section class="panel"><h3>GPU inference measurements</h3><p>Not recorded for this checkpoint.</p><p class="subtle">GPU pilot timings are never substituted for a different parent, pruned or recovered checkpoint.</p></section>':'';
 const provenance=Object.fromEntries(Object.entries(metric).filter(([key])=>!['image_metrics','patient_metrics','group_metrics','size','benchmark'].includes(key)));
 $('detail').innerHTML=`<section class="panel" style="margin-top:20px"><div class="label">SELECTED EXPERIMENT / ${esc(r.category.toUpperCase())}</div><h2 class="run-title" style="margin-top:12px">${esc(r.display_name)}</h2><p class="subtle">${esc(r.recipe_label)} / ${esc(r.samples)} evaluation images / ${esc(r.groups)} groups</p><div class="toolbar"><button id="download-report">Download complete metrics JSON</button><a href="${esc(r.report_uri)}">Original metrics file</a>${r.predictions_uri?`<a href="${esc(r.predictions_uri)}">Per-image predictions and probabilities</a>`:''}</div><details><summary>Readable identifier and original run identity</summary><pre>${esc(r.readable_id)}\nOriginal run: ${esc(r.run)}\nInternal role: ${esc(r.role)}\nSource: ${esc(r.report)}</pre></details>${bar('Image accuracy',r.accuracy)}${bar('Malignant sensitivity',r.sensitivity,true,'#209986')}${bar('Benign specificity',r.specificity,true,'#d58b32')}${bar('Group balanced acc.',r.group_balanced,true)}</section>
 <div class="grid">${classification(metric.image_metrics,'Image-level classification')}${classification(metric.group_metrics,'Primary groups: equal magnification weighting')}</div>
 <details class="panel"><summary>Secondary groups: equal image weighting</summary>${classification(metric.patient_metrics,'Secondary group classification')}</details>
 <div class="grid">${perf}${gpuMissing}</div>
 <div class="grid"><section class="panel"><h3>Model size, compression and sparsity</h3>${fields(metric.size||{},'size')}</section><section class="panel"><h3>Child fitting history</h3><p class="subtle">History belongs to this experiment, not separately to each model role. Repeated role rows must not be counted as extra fitting.</p>${chart}<details><summary>Every committed epoch and recorded field</summary>${historyTable}</details></section></div>
 <div class="grid"><section class="panel"><h3>Measured training resources and attempts</h3>${Object.keys(r.resources||{}).length?fields(r.resources,'resources'):'<p>Not recorded for this older run.</p>'}</section><section class="panel"><h3>Shared-parent and full-lifecycle budgets</h3>${r.baseline_budget?fields(r.baseline_budget,'budget'):'<p class="subtle">No baseline budget object recorded.</p>'}<details><summary>Full study cost, replayed work and attempt records</summary>${r.study_cost?fields(r.study_cost,'study_cost'):'<p>Not part of a recorded study ledger.</p>'}</details></section></div>
 <section class="panel" style="margin-top:20px"><h3>Configuration, protocol and provenance</h3><details><summary>Complete experiment configuration</summary>${fields(r.config,'config')}</details><details><summary>Study job definition</summary>${fields(r.study_job,'study_job')}</details><details><summary>All report attribution, aggregation and identity fields</summary>${fields(provenance,'report')}</details><details><summary>Complete original report JSON (canonical units)</summary><pre>${esc(JSON.stringify(metric,null,2))}</pre></details></section>`;
 $('download-report').onclick=()=>download(r.readable_id+'.json',JSON.stringify(bundle(r),null,2),'application/json');
}
$('search').oninput=render;$('phase').onchange=render;$('model').onchange=render;
$('export').onclick=()=>{const keys=['experiment_label','display_name','readable_id','run','stage_label','treatment_label','role_label','category','phase','split','model','magnification','seed','accuracy','group_balanced','sensitivity','specificity','cpu_median_ms','gpu_median_ms'];const quote=v=>'"'+String(v??'').replace(/"/g,'""')+'"';const rows=visible.map(r=>({...r,cpu_median_ms:latency(r,'cpu'),gpu_median_ms:latency(r,'cuda')}));download('breakhis-results.csv',[keys,...rows.map(r=>keys.map(k=>r[k]))].map(row=>row.map(quote).join(',')).join('\r\n'),'text/csv;charset=utf-8');};
$('footer').textContent=`Snapshot generated ${data.generated}. Refresh after rebuilding with python tools/build_results.py. All saved metrics are available per experiment; expand sections or download the complete bundle. Missing values mean not recorded, never zero. Readable labels do not rename runs/checkpoints. CSV accuracy is percent; other classification rates are fractions. ${data.warnings.length} unreadable entries skipped.`;
if(data.warnings.length){const details=document.createElement('details'),s=document.createElement('summary'),p=document.createElement('pre');s.textContent='Skipped report details';p.textContent=data.warnings.join('\n');details.append(s,p);$('footer').append(details);}
render();
