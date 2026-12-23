"""Builds results/explorer.html from results/curve.json: choose a cache size and
see what each policy keeps, and how well the model still predicts the text.

    python -m scripts.explorer        # standard library only
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOCK = 32
NAMES = {"full": "Keep everything", "sliding": "Newest only", "streaming": "First 4 and newest", "h2o": "Most used and newest"}


def smooth(losses):
    """Perplexity of each block of tokens."""
    return [round(math.exp(sum(part) / len(part)), 2) for part in (losses[i:i + BLOCK] for i in range(0, len(losses), BLOCK))]


def documents(entry):
    return {Path(k).stem: v for k, v in entry["documents"].items()}


def recall(entry):
    found = entry.get("niah") or entry
    trials = found.get("trials", [])
    return [sum(t["correct"] for t in trials), len(trials)] if trials else None


def build():
    data = json.loads((ROOT / "results" / "curve.json").read_text())
    rows = {"full": [data["full"]], **data["rows"]}
    out = {"names": NAMES, "context": data["ctx"], "docs": list(documents(data["rows"]["sliding"][0])), "runs": []}
    for policy, entries in rows.items():
        for e in entries:
            docs = documents(e)
            first = next(iter(docs.values()))
            out["runs"].append({
                "policy": policy, "budget": None if policy == "full" else first["budget"], "ppl": round(e["ppl_eval"], 1),
                "mib": round(first["peak_kv_bytes"] / 2**20, 1), "recall": recall(e),
                "curve": {k: smooth(v["nll_curve"]) for k, v in docs.items()},
            })
    return out


PAGE = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>What should a model forget?</title>
<style>body{margin:0;font:18px/1.5 "Avenir Next",Avenir,"Segoe UI",system-ui,sans-serif;color:#10242b;background:#fff}.in{max-width:1080px;margin:auto;padding:0 22px}.top{background:#0d4f5c;color:#fff;padding:52px 0 40px}h1{font-size:clamp(38px,6.6vw,74px);line-height:1;letter-spacing:-.03em;margin:0 0 18px}.top p{font-size:20px;max-width:36em;margin:0}
.pick{display:flex;flex-wrap:wrap;gap:8px;margin-top:26px}.pick label{cursor:pointer}.pick input{position:absolute;opacity:0}.pick span{display:flex;align-items:center;min-height:46px;padding:0 20px;border-radius:23px;background:#1c6d7c;font-weight:600}.pick input:checked+span{background:#ffd24a;color:#10242b}.pick input:focus-visible+span{outline:3px solid #fff;outline-offset:2px}
.p{display:grid;grid-template-columns:230px minmax(0,1fr) 210px;gap:8px 26px;align-items:center;padding:22px 0;border-bottom:2px solid #e3eaec}.p h2{font-size:22px;line-height:1.15;margin:0}.p small{font-size:15px;color:#50666e}.p b{font-size:34px;line-height:1;letter-spacing:-.02em;display:block}.strip{width:100%;height:46px;display:block;border-radius:6px;background:#e3eaec}.ends{display:flex;justify-content:space-between;font-size:14px;color:#50666e}
h3{font-size:28px;line-height:1.1;margin:44px 0 6px;letter-spacing:-.02em}#chart{width:100%;height:auto;display:block;overflow:visible}.key{display:flex;flex-wrap:wrap;gap:6px 24px;margin:10px 0 0}.key i{display:inline-block;width:22px;height:5px;border-radius:3px;margin-right:8px;vertical-align:middle}p{max-width:42em}select{font:inherit;min-height:46px;border:0;border-radius:23px;padding:0 18px;background:#e3eaec;color:inherit}
@media(max-width:760px){#chart text{font-size:32px}.p{grid-template-columns:1fr}.nums{display:flex;gap:10px;align-items:baseline}}</style>
<div class="top"><div class="in"><h1>What should a model forget?</h1><p>A language model keeps a note on every word it has read. This experiment let it keep only some, three different ways. Choose how many.</p><div class="pick" id="pick" role="radiogroup" aria-label="Tokens kept"></div></div></div>
<div class="in"><div id="rows"></div>
<h3>Where it goes wrong</h3><p>Lower is better: this is how unsure the model is about the next word as it reads. The dashed line marks when the cache fills and the first notes are dropped.</p>
<select id="doc" aria-label="Book"></select><svg id="chart" viewBox="0 0 1000 380" role="img" aria-label="Uncertainty while reading, for each policy"></svg><div class="key" id="key"></div>
<p style="margin:26px 0 60px">Measured on Qwen2.5 0.5B with two novels. The passkey test has six related trials for each setting, so treat it as a direction. The strip for “most used” is a sketch: its newest half is exact, but the older notes it keeps differ in every attention head.</p></div>
<script>const D=__DATA__,C={full:'#8a9ba1',sliding:'#d6402b',streaming:'#0d7d8f',h2o:'#c98a00'},$=i=>document.getElementById(i),N=D.context,budgets=[...new Set(D.runs.map(r=>r.budget).filter(Boolean))].sort((a,b)=>a-b);let B=budgets[0];
$('pick').innerHTML=budgets.map(b=>`<label><input type="radio" name="b" value="${b}"${b==B?' checked':''}><span>${b} words</span></label>`).join('').replaceAll(' words',' tokens');
$('doc').innerHTML=D.docs.map(d=>`<option value="${d}">${d.replaceAll('_',' ').replace(/\\b(?!and\\b)\\w/g,c=>c.toUpperCase())}</option>`).join('');
function strip(p){const r=(x,w)=>`<rect x="${x}" width="${Math.max(w,3)}" height="46" fill="${C[p]}"/>`;if(p=='full')return r(0,N);if(p=='sliding')return r(N-B,B);if(p=='streaming')return r(0,10)+r(N-B+4,B-4);let s=r(N-B/2,B/2),n=Math.min(60,B/8),w=B/2/n;for(let i=0;i<n;i++){const t=i/n;s+=r(Math.round((t*t*.75+t*.25)*(N-B/2-w)),w)}return s}
function draw(){const runs=['full','sliding','streaming','h2o'].map(p=>D.runs.find(r=>r.policy==p&&(p=='full'||r.budget==B))),doc=$('doc').value;
$('rows').innerHTML=runs.map(r=>`<div class="p"><div><h2>${D.names[r.policy]}</h2><small>${r.mib} MiB of notes</small></div><div><svg class="strip" viewBox="0 0 ${N} 46" preserveAspectRatio="none" aria-hidden="true">${strip(r.policy)}</svg><div class="ends"><span>First token</span><span>Newest</span></div></div><div class="nums"><b>${r.ppl}</b><small>perplexity${r.recall?`, found ${r.recall[0]} of ${r.recall[1]} passkeys`:''}</small></div></div>`).join('');
const top=1000,y=v=>330-Math.log10(Math.min(Math.max(v,1),top))/3*310,n=runs[0].curve[doc].length,x=i=>50+i/(n-1)*940;
$('chart').innerHTML=[1,10,100,1000].map(v=>`<line x1="50" x2="990" y1="${y(v)}" y2="${y(v)}" stroke="#e3eaec" stroke-width="2"/><text x="40" y="${y(v)+6}" text-anchor="end" font-size="17" fill="#50666e">${v}</text>`).join('')+`<line x1="${x(B/32)}" x2="${x(B/32)}" y1="15" y2="330" stroke="#10242b" stroke-width="2" stroke-dasharray="6 6"/>`+runs.map(r=>`<polyline fill="none" stroke="${C[r.policy]}" stroke-width="${r.policy=='full'?5:3}" stroke-linejoin="round" points="${r.curve[doc].map((v,i)=>x(i).toFixed(1)+','+y(v).toFixed(1)).join(' ')}"/>`).join('')+`<text x="50" y="362" font-size="17" fill="#50666e">Start of the text</text><text x="990" y="362" font-size="17" fill="#50666e" text-anchor="end">${(n*32).toLocaleString('en')} tokens in</text>`;
$('key').innerHTML=runs.map(r=>`<span><i style="background:${C[r.policy]}"></i>${D.names[r.policy]}</span>`).join('')}
$('pick').onchange=e=>{B=+e.target.value;draw()};$('doc').onchange=draw;draw()</script></html>"""

if __name__ == "__main__":
    (ROOT / "results" / "explorer.html").write_text(PAGE.replace("__DATA__", json.dumps(build(), separators=(",", ":"))), encoding="utf-8")
    print("Wrote results/explorer.html")
