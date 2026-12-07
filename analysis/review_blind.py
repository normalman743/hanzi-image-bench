"""盲评页：先只看图打 0/1/2（相对于你读到的字），再点「揭晓」看目标字和 GPT，回答"是不是目标字"。
最终人工档 = 是目标字 ? 盲评档 : 0（和 pipeline 的代码判定一样）。
用法：python3 review_blind.py <rubric_test 下的 GPT jsonl> → 结果目录 review_blind.html"""
import html, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"))
import grok_judge as G  # noqa: E402
import codex_judge as C  # noqa: E402

E = html.escape
SRC = sys.argv[1] if len(sys.argv) > 1 else "gpt_v3_single20.jsonl"
recs = [json.loads(l) for l in open(f"{G.WORK}/rubric_test/{SRC}", encoding="utf-8") if '"ai"' in l]
recs.sort(key=lambda r: r["file"])

def ref(c):
    fonts = (("宋体", "Songti SC"), ("黑体", "PingFang SC"), ("楷体", "Kaiti SC"))
    return '<div class="ref">' + "".join(f'<span style="font-family:\'{f}\'">{E(c or "")}<small>{n}</small></span>' for n, f in fonts) + "</div>"


trs = []
for i, r in enumerate(recs, 1):
    a, s = r["ai"], C.v3_score(r)
    lv = 2 if s["图严格"] else 1 if s["图宽松"] else 0
    why = "读成别的字" if a.get("read") not in ("□", None, "") and G.norm(a.get("read")) != G.norm(r["target"]) else "认不出" if lv == 0 else ""
    gpt = (f'<span class="big">{E(a.get("read") or "")}</span> 档 {a.get("grade")}<br><small>{E(a.get("note") or "")}</small>'
           f'<br><b>最终 {lv}</b>{"（" + why + "）" if why else ""}')
    btn = "".join(f'<button data-g="{g}">{g}</button>' for g in (0, 1, 2))
    trs.append(f'<tr data-f="{E(r["file"])}" data-gpt="{lv}"><td>#{i}<br><a href="{r["task"]}/{r["file"]}" target="_blank">'
               f'<img src="{r["task"]}/{r["file"]}"></a></td>'
               f'<td><div class="btns">{btn}</div><textarea placeholder="备注（错在哪里）"></textarea></td>'
               f'<td>目标{ref(r["target"])}'
               f'<div class="tq">图上是目标字吗？<button data-t="1">是</button><button data-t="0">否</button></div>'
               f'<div class="fin"></div></td>'
               f'<td>{gpt}</td></tr>')

page = """<!doctype html><meta charset="utf-8"><title>盲评</title>
<style>body{font-family:-apple-system,"PingFang SC",sans-serif;margin:16px}
table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:8px;vertical-align:top}
th{background:#f4f4f4;position:sticky;top:0}img{width:300px}.big{font-size:30px}
.btns button,.tq button{font-size:18px;min-width:40px;margin:4px 4px 4px 0;cursor:pointer}button.on{background:#333;color:#fff}
textarea{width:220px;height:60px}.ref{font-size:44px;line-height:1.1}.ref span{display:inline-block;margin-right:10px;text-align:center}.ref small{display:block;font-size:11px;color:#888}
.fin{margin-top:6px;font-weight:bold}.same{color:#080}.diff{color:#c00}</style>
<p><b>""" + E(SRC) + """</b>　对照目标字的标准字形打 0/1/2、写备注，并回答图上是不是目标字。
<button id="exp">导出 CSV</button> <span id="cnt"></span></p>
<table><tr><th>图</th><th>我的打分</th><th>目标字（标准字体）</th><th>GPT</th></tr>
""" + "".join(trs) + """</table>
<script>
const K='blind_""" + E(SRC) + """';const S=JSON.parse(localStorage.getItem(K)||'{}');
const rows=[...document.querySelectorAll('tr[data-f]')];
const save=()=>localStorage.setItem(K,JSON.stringify(S));
const fin=s=>(s.g===undefined||s.t===undefined)?undefined:(s.t?s.g:0);
function paint(tr){const s=S[tr.dataset.f]||{};
 tr.querySelectorAll('.btns button').forEach(b=>b.classList.toggle('on',+b.dataset.g===s.g));
 tr.querySelectorAll('.tq button').forEach(b=>b.classList.toggle('on',+b.dataset.t===s.t));
 tr.querySelector('textarea').value=s.n||'';
 const f=fin(s),g=+tr.dataset.gpt;
 tr.querySelector('.fin').innerHTML=f===undefined?'':`我的最终 ${f}　GPT 最终 ${g}　<span class="${f===g?'same':'diff'}">${f===g?'一致':'不一致'}</span>`;
 document.getElementById('cnt').textContent='已评 '+rows.filter(r=>(S[r.dataset.f]||{}).g!==undefined).length+'/'+rows.length;}
rows.forEach(tr=>{const f=tr.dataset.f;const up=o=>{S[f]={...(S[f]||{}),...o};save();paint(tr)};
 tr.querySelectorAll('.btns button').forEach(b=>b.onclick=()=>{const s=S[f]||{};up({g:+b.dataset.g})});
 tr.querySelectorAll('.tq button').forEach(b=>b.onclick=()=>up({t:+b.dataset.t}));
 tr.querySelector('textarea').oninput=e=>up({n:e.target.value});
 paint(tr)});
document.getElementById('exp').onclick=()=>{const q=s=>'"'+String(s??'').replace(/"/g,'""')+'"';
 const lines=['file,人工三档,是目标字,人工最终,GPT最终,备注'].concat(rows.map(tr=>{const s=S[tr.dataset.f]||{};
  return [tr.dataset.f,s.g??'',s.t??'',fin(s)??'',tr.dataset.gpt,q(s.n)].join(',')}));
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\ufeff'+lines.join('\\n')],{type:'text/csv'}));
 a.download='blind_single20.csv';a.click()};
</script>"""
p = os.path.join(G.RES, "review_blind.html")
open(p, "w", encoding="utf-8").write(page)
print(len(recs), "张 →", p)
