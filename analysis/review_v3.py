"""人工 40 张：人工 vs 旧 rubric（v2）vs 新 rubric（v3）并排看，可以改人工三档和备注，导出成 review_gpt40.csv 同格式。
→ 结果目录 review_v3.html"""
import csv, html, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"))
import grok_judge as G  # noqa: E402
import codex_judge as C  # noqa: E402

E = html.escape
L = lambda p: {json.loads(l)["file"]: json.loads(l) for l in open(p, encoding="utf-8") if '"ai"' in l}
# 用法：python3 review_v3.py [左栏 jsonl 名] [右栏 jsonl 名] [人工 csv]（都在 rubric_test/ 下，人工在 ~/Downloads/）
A = sys.argv[1] if len(sys.argv) > 1 else "gpt_rubric.jsonl"
B = sys.argv[2] if len(sys.argv) > 2 else "gpt_v3_run2.jsonl"
H = sys.argv[3] if len(sys.argv) > 3 else "review_gpt40.csv"
v2 = L(f"{G.WORK}/rubric_test/{A}")
v3 = L(f"{G.WORK}/rubric_test/{B}")
hum = [(r["file"], int(r["人工三档"]), r["备注"]) for r in
       csv.DictReader(open(os.path.expanduser(f"~/Downloads/{H}"), encoding="utf-8-sig"))]


def v2_cell(r):
    a = r["ai"]
    g, detail, ok = C.rubric_score(r)
    if r["task"] == "1_single_char":
        rd = f'<span class="big">{E(a.get("read") or "")}</span> 档 {a.get("grade")}'
    elif r["task"] == "2_simple_scene":
        rd = " ".join(f'{E(x.get("c", ""))}<sub>{x.get("g")}</sub>' for x in a.get("chars") or [])
    else:
        rd = " / ".join(" ".join(f'{E(x.get("c", ""))}<sub>{x.get("g")}</sub>' for x in s) for s in a.get("signs") or [] if isinstance(s, list))
    return f'<b>{"对" if ok else "错"}</b><br>{rd}<br><small>{E(a.get("note") or "")}</small>'


def v3_cell(r):
    a = r["ai"]
    s = C.v3_score(r)
    lv = 2 if s["图严格"] else 1 if s["图宽松"] else 0

    def ch(x):
        return f'{E(x.get("read", ""))}<sub>{x.get("grade")}</sub>'
    notes = []
    if r["task"] == "1_single_char":
        rd = f'<span class="big">{E(a.get("read") or "")}</span> 档 {a.get("grade")}'
        notes = [a.get("note")]
    elif r["task"] == "2_simple_scene":
        rd = " ".join(ch(x) for x in a.get("chars") or [])
        notes = [f'{x.get("read")}：{x.get("note")}' for x in a.get("chars") or [] if x.get("note")]
    else:
        sg = [s_.get("chars") or [] for s_ in a.get("signs") or [] if isinstance(s_, dict)]
        rd = " / ".join(" ".join(ch(x) for x in s_) for s_ in sg)
        notes = [f'{x.get("read")}：{x.get("note")}' for s_ in sg for x in s_ if x.get("note")]
    desc = a.get("description")
    return lv, (f'<b>{["错", "宽松对", "严格对"][lv]}</b>（图档 {lv}，逐字 {E(s["字档"])}）<br>{rd}<br>'
                f'<small>{"<br>".join(E(n) for n in notes if n)}</small>'
                + (f'<br><small class="desc">整体：{E(desc)}</small>' if desc else ""))


rows = []
for f, h, note in hum:
    r3 = v3[f]
    lv, c3 = v3_cell(r3)
    kind = "对错不同" if (lv >= 1) != (h >= 1) else "档不同" if lv != h else "一致"
    tgt = r3.get("target") or " | ".join(r3.get("targets", []))
    left = v3_cell(v2[f])[1] if A.startswith("gpt_v3") else v2_cell(v2[f])
    rows.append((["对错不同", "档不同", "一致"].index(kind), f, kind, tgt, h, note, left, c3, r3["task"]))
rows.sort()

trs = []
for _, f, kind, tgt, h, note, c2, c3, task in rows:
    btn = "".join(f'<button data-g="{g}">{g}</button>' for g in (0, 1, 2))
    trs.append(f'<tr data-f="{E(f)}" data-h="{h}" data-kind="{kind}" data-note="{E(note)}">'
               f'<td><span class="tag {kind}">{kind}</span><br><small>{E(f)}</small><br>'
               f'<a href="{task}/{f}" target="_blank"><img src="{task}/{f}" loading="lazy"></a></td>'
               f'<td class="tgt">{E(tgt)}</td>'
               f'<td><div class="orig">原判 <b>{h}</b>：{E(note) or "—"}</div><div class="btns">{btn}</div>'
               f'<textarea placeholder="我的备注"></textarea><div class="chg"></div></td>'
               f'<td>{c2}</td><td>{c3}</td></tr>')

page = """<!doctype html><meta charset="utf-8"><title>人工 vs v2 vs v3（40 张）</title>
<style>body{font-family:-apple-system,"PingFang SC",sans-serif;margin:16px}
table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:6px;vertical-align:top;max-width:300px}
th{background:#f4f4f4;position:sticky;top:0}img{max-width:280px;max-height:280px}
.big{font-size:30px}.tgt{font-size:24px;max-width:160px}sub{color:#c00;font-size:11px}
.tag{padding:1px 6px;border-radius:4px;font-size:12px}.对错不同{background:#fcc}.档不同{background:#ffe7a8}.一致{background:#d8f0d8}
.btns button{font-size:18px;width:40px;margin:4px 4px 4px 0;cursor:pointer}.btns button.on{background:#333;color:#fff}
textarea{width:240px;height:60px}.chg{color:#c00;font-size:12px}.desc{color:#555}
#bar{margin-bottom:10px}#bar label{margin-right:12px}</style>
<div id="bar"><b>人工（""" + E(H) + """）vs """ + E(A) + """ vs """ + E(B) + """</b>
<label><input type="radio" name="f" value="all" checked> 全部</label>
<label><input type="radio" name="f" value="dis"> 只看不一致</label>
<button id="exp">导出 CSV（review_gpt40 同格式）</button> <span id="cnt"></span></div>
<table><tr><th>图</th><th>目标</th><th>我的判断（可改）</th><th>""" + E(A) + """</th><th>""" + E(B) + """（分类按这栏）</th></tr>
""" + "".join(trs) + """</table>
<script>
const K='review_v3_40';const S=JSON.parse(localStorage.getItem(K)||'{}');
const rows=[...document.querySelectorAll('tr[data-f]')];
function cur(tr){const f=tr.dataset.f;const s=S[f]||{};return{g:s.g!==undefined?s.g:+tr.dataset.h,n:s.n!==undefined?s.n:tr.dataset.note}}
function paint(tr){const c=cur(tr);tr.querySelectorAll('.btns button').forEach(b=>b.classList.toggle('on',+b.dataset.g===c.g));
 tr.querySelector('textarea').value=c.n;
 const ch=(c.g!==+tr.dataset.h)||(c.n!==tr.dataset.note);tr.querySelector('.chg').textContent=ch?'已改动':'';
 document.getElementById('cnt').textContent='已改 '+rows.filter(r=>{const x=cur(r);return x.g!==+r.dataset.h||x.n!==r.dataset.note}).length+' 张';}
function save(){localStorage.setItem(K,JSON.stringify(S))}
rows.forEach(tr=>{const f=tr.dataset.f;
 tr.querySelectorAll('.btns button').forEach(b=>b.onclick=()=>{S[f]={...cur(tr),g:+b.dataset.g};save();paint(tr)});
 tr.querySelector('textarea').oninput=e=>{S[f]={...cur(tr),n:e.target.value};save();paint(tr)};
 paint(tr)});
document.querySelectorAll('input[name=f]').forEach(r=>r.onchange=()=>rows.forEach(tr=>tr.style.display=(r.value==='dis'&&r.checked&&tr.dataset.kind==='一致')?'none':''));
document.getElementById('exp').onclick=()=>{const q=s=>'"'+String(s).replace(/"/g,'""')+'"';
 const lines=['file,人工三档,备注'].concat(rows.map(tr=>{const c=cur(tr);return tr.dataset.f+','+c.g+','+q(c.n)}));
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\ufeff'+lines.join('\\n')],{type:'text/csv'}));
 a.download='review_gpt40_new.csv';a.click()};
</script>"""
p = os.path.join(G.RES, "review_v3.html")
open(p, "w", encoding="utf-8").write(page)
print({k: sum(1 for r in rows if r[2] == k) for k in ("对错不同", "档不同", "一致")}, "→", p)
