"""Standalone interactive display of saved scientific curve tables, no CDN."""
import csv,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
folder=root/'artifacts/runs/f1-data-scale/v1/analysis'
rows=list(csv.DictReader((folder/'learning-curves.csv').open()))
for row in rows:
 for key in ['epoch','seed','rows','optimizer_steps','samples_seen','selected']:row[key]=int(row[key])
 for key in ['train_kl','dev_kl']:row[key]=float(row[key])
html='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>F1数据规模学习曲线</title>
<style>body{font:16px system-ui;max-width:1000px;margin:32px auto;padding:0 20px;color:#202a36}select{font:inherit;padding:6px}svg{width:100%;background:#fafbfc;border:1px solid #dfe5ec}p{line-height:1.6}</style>
<h1>F1数据规模学习曲线</h1><p>记录日期：2026-12-02。共同完整epoch、固定F1-H64；每行暴露次数相同，总计算量随规模增加。曲线来自保存的训练/开发指标，确认集只评价冻结选点。</p>
<label>指标 <select id="metric"><option value="dev_kl">新开发集KL</option><option value="train_kl">训练集KL</option></select></label>
<label>种子 <select id="seed"><option value="mean">三个种子均值</option><option>1729</option><option>1730</option><option>1731</option></select></label>
<svg id="chart" viewBox="0 0 1000 560"></svg><p>A蓝色，B橙色，C绿色；图例同时显示有效训练行数。查看单个种子时，黑边圆点标记开发集选定轮次。KL越低，越接近固定教师概率；它本身不等于棋力。数据表见同目录learning-curves.csv。</p>
<script>const data=DATA;const colors={A:'#2864b2',B:'#d17b13',C:'#168063'};const ns='http://www.w3.org/2000/svg';
function draw(){const svg=document.querySelector('#chart');svg.replaceChildren();const metric=document.querySelector('#metric').value,seed=document.querySelector('#seed').value;
const lines=['A','B','C'].map(level=>{let rs=data.filter(r=>r.level===level&&(seed==='mean'||String(r.seed)===seed));let es=[...new Set(rs.map(r=>r.epoch))];return {level,points:es.map(epoch=>{let vs=rs.filter(r=>r.epoch===epoch);return {epoch,value:vs.reduce((a,r)=>a+r[metric],0)/vs.length};})};});
const max=Math.max(1e-9,...lines.flatMap(l=>l.points.map(p=>p.value)))*1.08;function add(tag,attrs,text){let node=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([k,v])=>node.setAttribute(k,v));if(text)node.textContent=text;svg.append(node);return node;}
for(let i=0;i<=5;i++){let y=500-i*90;add('line',{x1:70,x2:950,y1:y,y2:y,stroke:'#dfe5ec'});add('text',{x:10,y:y+5,'font-size':14},(max*i/5).toFixed(2));}
for(let epoch of [0,8,16,32,48,64]){let x=70+epoch/64*880;add('text',{x:x-8,y:532,'font-size':14},String(epoch));}
add('text',{x:420,y:555,'font-size':15},'完整epoch（每行暴露次数）');
lines.forEach((l,i)=>{let points=l.points.map(p=>(70+p.epoch/64*880)+','+(500-p.value/max*450)).join(' ');add('polyline',{points,fill:'none',stroke:colors[l.level],'stroke-width':3});l.points.forEach(p=>{let node=add('circle',{cx:70+p.epoch/64*880,cy:500-p.value/max*450,r:4,fill:colors[l.level]});let title=document.createElementNS(ns,'title');title.textContent=l.level+' epoch '+p.epoch+': '+p.value.toFixed(6);node.append(title);});if(seed!=='mean'){let selected=data.find(r=>r.level===l.level&&String(r.seed)===seed&&r.selected===1);add('circle',{cx:70+selected.epoch/64*880,cy:500-selected[metric]/max*450,r:7,fill:colors[l.level],stroke:'#111','stroke-width':2});}let count=data.find(r=>r.level===l.level).rows;add('text',{x:550+i*140,y:30,fill:colors[l.level],'font-size':16},l.level+' ('+count+'行)');});}
document.querySelectorAll('select').forEach(s=>s.addEventListener('change',draw));draw();</script></html>'''.replace('DATA',json.dumps(rows,separators=(',',':')))
(folder/'learning-curves.html').write_text(html)
print('offline curve visualization exported')
