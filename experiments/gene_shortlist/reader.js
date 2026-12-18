const data = JSON.parse(document.querySelector('#records').textContent);
const el = id => document.getElementById(id);
const groupNames = {ref:'常规五折',cancer:'癌症家族留出',nervous:'神经系统家族留出',cardiovascular:'心血管家族留出',immune:'免疫系统家族留出',external:'DrugMechDB 外部'};
const methodNames = {A:'A　相似疾病治疗迁移',B:'B　靶点只破并列',C:'C　靶点调全榜',D:'D　图文调全榜',E:'E　图文只破并列'};
const statusNames = {gained:'新增',lost:'挤出',kept:'保留',outside:'榜外'};
function option(select,value,label){select.add(new Option(label,value))}
function fillTable(id,headers,rows){
 const t=el(id);t.replaceChildren();
 const hr=t.createTHead().insertRow();
 headers.forEach(x=>{const h=document.createElement('th');h.textContent=x;hr.append(h)});
 const b=t.createTBody();for(const row of rows){const tr=b.insertRow();for(const x of row){tr.insertCell().textContent=x}}
}
function diseases(){
 const prefix=el('cohort').value+'|';const ds=[...new Set(Object.keys(data.rows).filter(k=>k.startsWith(prefix)).map(k=>k.split('|')[1]))];
 el('disease').replaceChildren();ds.sort((a,b)=>data.names[a].localeCompare(data.names[b])).forEach(d=>option(el('disease'),d,data.names[d]));
 if(ds.includes('Disease::DOID:2531'))el('disease').value='Disease::DOID:2531';show()
}
const range=(a,b)=>a===b?String(a):a+'–'+b;
function show(){
 const k=['cohort','disease','budget','method'].map(x=>el(x).value).join('|');
 const [top,logs]=data.rows[k];const hits=top.reduce((a,x)=>a+x[1],0);
 el('casecount').textContent='本名单筛出 20 种药，其中 '+hits+' 种有该病治疗记录。相对 A 新增 '+logs.filter(x=>x[9]==='gained').length+' 种，挤出 '+logs.filter(x=>x[9]==='lost').length+' 种。';
 fillTable('shortlist',['名次','候选药物','有该病治疗记录'],top.map((x,i)=>[i+1,data.drugs[x[0]],x[1]?'有':'未收录']));
 fillTable('audit',['药物','变化','A 分数','A 名次区间','调整后名次区间','实际名次','排名主分／次分','参考清单次数','靶点重合数','单按靶点名次区间','重合基因'],logs.slice().sort((a,b)=>a[6]-b[6]).map(x=>[data.drugs[x[0]],statusNames[x[9]],x[1],range(x[2],x[3]),range(x[4],x[5]),x[6],x[12]+' / '+x[13],x[7],x[8],range(x[10],x[11]),x[14]||'—']));
}
for(const [k,v] of Object.entries(groupNames))option(el('cohort'),k,v);
for(const [k,v] of [[1,'1 个'],[5,'5 个'],[10,'10 个'],[20,'20 个'],[0,'全部']])option(el('budget'),k,v);
for(const [k,v] of Object.entries(methodNames))option(el('method'),k,v);
el('method').value='D';el('budget').value='0';el('cohort').onchange=diseases;
for(const id of ['method','budget','disease'])el(id).onchange=show;
diseases();
