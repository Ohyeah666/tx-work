"""Build a portable, offline HTML report with searchable per-map results."""
from pathlib import Path
import csv, json, base64, html, re
import markdown
root=Path(__file__).resolve().parent
def filedata(p):
    return 'data:image/png;base64,'+base64.b64encode((root/p).read_bytes()).decode()
def rows(name):
    with (root/name).open() as src:
        return list(csv.DictReader(src))
maps={}
for row in rows('maps.csv'):
    k=row['dataset'],row['map']
    maps.setdefault(k,{})[row['mode']]=row
records=[]
for (d,n),m in maps.items():
    f=m['full']
    a,b,c,r=[float(m[k]['distance']) for k in ('disable_h7','disable_h8','disable_both','repro')]
    v=float(f['distance'])
    records.append([d,n,round(v,2),round(a,2),round(b,2),round(c,2),round(v-c,2),round(r,2),
                    round(float(f['d95']),2) if f['d95'] else None,round(float(f['coverage'])*100,2),int(f['steps']),int(f['done'])])
assert len(records)==200
body=markdown.markdown((root/'report.md').read_text(),extensions=['tables','toc','sane_lists'])
body=re.sub(r'src="([^"]+\.png)"',lambda m:'src="'+filedata(m.group(1))+'"',body)
page="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ARiADNE · 第 8,864 集实验诊断</title>
<style>
*{box-sizing:border-box} body{font:16px/1.8 system-ui,"Noto Sans CJK SC",sans-serif;color:#243c50;margin:0;background:#f4f7f9}
main{background:white;max-width:1030px;margin:22px auto 64px;padding:5% 6%;border-top:5px solid #007a73}
header{font-size:13px;letter-spacing:.12em;color:#007a73;font-weight:600}
h1,h2,h3{color:#143149;line-height:1.4} h1{font-size:2em} h2{margin-top:2em;padding-top:1.1em;border-top:1px solid #dce5eb;font-size:1.45em} h3{margin-top:1.6em;font-size:1.13em}
p,li{overflow-wrap:anywhere}a{color:#006e68;text-underline-offset:4px}blockquote{margin:1.5em 0;padding:5px 18px;background:#eaf5f3;border-left:4px solid #007a73}
img{width:100%;height:auto}table{font-size:.9em;border-collapse:collapse;width:100%;line-height:1.55;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #dce5eb;padding:9px 10px;text-align:left}th{background:#eaf0f5;font-weight:600}
code{font-size:.92em;color:#274d6b;background:#f2f6f9;padding:1px 4px;border-radius:3px} li{margin-bottom:8px}
input,select,button{font:inherit;padding:5px 10px;border:1px solid #cad7dd;border-radius:4px;background:white;color:#25445c;max-width:100%}
button{cursor:pointer}#grid{overflow:auto;max-height:480px;margin-top:10px}#grid th{position:sticky;top:0}#grid td{white-space:nowrap}#grid th button{white-space:nowrap;border:0;background:none;padding:0}
.fail{background:#fcefe9}.pos{color:#b34126}.neg{color:#00685e}
@media(max-width:760px){main{margin:0;padding:6% 4%}table{display:block;overflow:auto}td,th{min-width:72px;padding:6px}h1{font-size:1.6em}}
@media print{body,main{background:white;margin:0;padding:0}h2,h3{break-after:avoid} table,blockquote,img,tr{break-inside:avoid}#explore,header a{display:none}body{font-size:11pt}}
</style>
<main><header>ARiADNE　/　实验记录　　2026.12.19　　<a href="#explore">逐图查阅 ↓</a></header>"""+body+"""
<section id="explore"><h2>逐图查阅</h2>
<p>各列为实走距离，差值为 Full 减双关。绿色表示 Full 更短。浅橙色行表示 Full 超时，破折号表示未到 95%。点击列名排序。</p>
<select id="ds" aria-label="地图集"><option value="">全部地图</option><option>complex</option><option>test</option></select>
<select id="status" aria-label="结果"><option value="">全部结果</option><option value="fail">Full 超时</option><option value="win">Full 更短</option><option value="lose">Full 更远</option><option value="tie">路程相同</option></select>
<input id="search" aria-label="地图名" placeholder="输入文件名"><span id="count"></span>
<div id="grid"><table><thead><tr id="head"></tr></thead><tbody id="rows"></tbody></table></div></section>
</main>
<script>
const data="""+json.dumps(records)+""";
const el=id=>document.getElementById(id);
let idx=6,sign=-1;
const cols=['集合','地图','Full','关 H7','关 H8','双关','差值','成熟原版','Full D95','覆盖 %','步数'];
function show(){
 const ds=el('ds').value,s=el('status').value,q=el('search').value.trim();
 const rows=data.filter(v=>(!ds||v[0]===ds)&&v[1].includes(q)&&(!s||(s==='fail'&&!v[11])||(s==='win'&&v[6]<0)||(s==='lose'&&v[6]>0)||(s==='tie'&&v[6]===0)));
 rows.sort((a,b)=>sign*((a[idx]>b[idx])-(a[idx]<b[idx])));
 el('count').textContent='　'+rows.length+' 张';
 el('rows').replaceChildren(); el('head').replaceChildren();
 cols.forEach((label,i)=>{let h=document.createElement('th'),btn=document.createElement('button');btn.textContent=label+(i===idx?(sign<0?' ↓':' ↑'):'');btn.onclick=()=>{sign=idx===i?-sign:1;idx=i;show()};h.append(btn);el('head').append(h)});
 rows.forEach(v=>{let tr=el('rows').insertRow();if(!v[11])tr.className='fail';cols.forEach((_,i)=>{let td=tr.insertCell();td.textContent=v[i]??'—';if(i===6)td.className=v[i]>0?'pos':v[i]<0?'neg':''})});
}
['ds','status','search'].forEach(k=>el(k).oninput=show);show();
</script></html>"""
(root/'report.html').write_text(page)
