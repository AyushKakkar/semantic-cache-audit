"""Local labelling page for handlabel_300.csv. Nothing leaves your Mac.

Run:   .venv/bin/python handlabel/label_app.py
Open:  http://127.0.0.1:8765

Every label is written straight into handlabel_300.csv as you go, so you can close the tab or stop the
server (Ctrl+C) at any point and carry on later where you left off.

Keys:  T time-sensitive   L location   P personal   C creative   (each toggles)
       Enter  save and next          Space  save as timeless (all 0) and next
       ← / →  previous / next        N  write a note (Esc to leave the note box)
"""
import csv
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "handlabel_300.csv"
COLS = ["time_sensitive", "location_dependent", "personal", "creative"]
FIELDS = ["id", "text", *COLS, "notes"]
LOCK = threading.Lock()  # one write at a time


def load():
    with CSV.open(newline="") as f:
        return list(csv.DictReader(f))


def save(rows):
    tmp = CSV.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in FIELDS} for r in rows)
    tmp.replace(CSV)  # atomic: a crash can't leave a half-written file


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Cacheability labels</title>
<style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1f;--mute:#6b6b70;--line:#dcdad5;--on:#1f6feb;--ok:#1a7f37}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--card:#212124;--ink:#ececee;--mute:#9a9aa0;--line:#38383c;--on:#4c8dff;--ok:#3fb950}}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 -apple-system,system-ui,sans-serif}
main{max-width:760px;margin:0 auto;padding:28px 16px}
.top{display:flex;justify-content:space-between;color:var(--mute);font-size:14px}
.bar{height:4px;background:var(--line);border-radius:2px;margin:8px 0 22px}.bar i{display:block;height:100%;background:var(--ok);border-radius:2px}
.q{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:20px 22px;font-size:18px;white-space:pre-wrap;word-wrap:break-word;min-height:90px}
.prompt{color:var(--mute);font-size:14px;margin:16px 0 10px}
.btns{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
button{font:inherit;text-align:left;padding:12px 14px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);cursor:pointer}
button b{display:inline-block;width:22px;color:var(--mute)}button small{display:block;color:var(--mute);font-size:13px}
button.on{border-color:var(--on);box-shadow:inset 0 0 0 1px var(--on)}button.on b{color:var(--on)}
.row{display:flex;gap:10px;margin-top:12px;flex-wrap:wrap}.row button{flex:1;text-align:center}
textarea{width:100%;box-sizing:border-box;margin-top:12px;font:inherit;font-size:14px;padding:8px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);height:44px}
.status{font-size:13px;color:var(--mute);margin-top:10px;min-height:1.2em}.done{color:var(--ok)}
.keys{font-size:13px;color:var(--mute);margin-top:22px;border-top:1px solid var(--line);padding-top:12px}
@media (max-width:560px){.btns{grid-template-columns:1fr}}
</style></head><body><main>
<div class="top"><span id="pos"></span><span id="count"></span></div><div class="bar"><i id="fill"></i></div>
<div class="q" id="q"></div>
<div class="prompt">Would one saved answer still be right for a different person, somewhere else, a year from now? Tick what stops it.</div>
<div class="btns">
 <button data-k="time_sensitive"><b>T</b>Time-sensitive<small>depends on today's date / changes within months</small></button>
 <button data-k="location_dependent"><b>L</b>Location-dependent<small>depends on where they are, place not stated</small></button>
 <button data-k="personal"><b>P</b>Personal<small>depends on facts about them not in the question</small></button>
 <button data-k="creative"><b>C</b>Creative<small>new content; many answers are fine</small></button>
</div>
<div class="row"><button id="prev">← Back</button><button id="timeless">Space · Timeless</button><button id="next">Enter · Save &amp; next</button></div>
<textarea id="note" placeholder="N · note (optional, Esc to leave)"></textarea>
<div class="status" id="status"></div>
<div class="keys">T L P C toggle · Enter save &amp; next · Space timeless &amp; next · ← → move · N note · Saved straight to handlabel_300.csv</div>
</main><script>
const COLS=["time_sensitive","location_dependent","personal","creative"];
let rows=[],i=0,sel={};
const $=id=>document.getElementById(id);
const labelled=r=>COLS.every(c=>r[c]==="0"||r[c]==="1");
async function init(){rows=await (await fetch("/rows")).json();i=rows.findIndex(r=>!labelled(r));if(i<0)i=rows.length-1;show();}
function show(){const r=rows[i];$("q").textContent=r.text;
 sel={};COLS.forEach(c=>sel[c]=r[c]==="1");$("note").value=r.notes||"";paint();
 const n=rows.filter(labelled).length;$("pos").textContent=`Question ${i+1} of ${rows.length}`+(labelled(r)?" · already labelled":"");
 $("count").textContent=`${n} done`;$("fill").style.width=(100*n/rows.length)+"%";}
function paint(){document.querySelectorAll("[data-k]").forEach(b=>b.classList.toggle("on",sel[b.dataset.k]));}
let queue=Promise.resolve(),failed=false;
function save(allZero){const idx=i,r=rows[idx];COLS.forEach(c=>r[c]=(!allZero&&sel[c])?"1":"0");r.notes=$("note").value.trim();
 const body=JSON.stringify({index:idx,row:{...r}});
 queue=queue.then(()=>fetch("/save",{method:"POST",body})).then(res=>{if(!res.ok)throw 0;if(!failed)$("status").textContent="Saved"})
  .catch(()=>{failed=true;$("status").textContent="Save failed. Is the server still running? Restart it and reload; unsaved rows will show as not done."});}
function advance(allZero){save(allZero);
 if(i<rows.length-1){i++;show()}else{show();queue.then(()=>{if(!failed)$("status").innerHTML='<span class="done">All 300 done. You can close this tab and stop the server.</span>'})}}
function move(d){i=Math.max(0,Math.min(rows.length-1,i+d));show();$("status").textContent=""}
document.querySelectorAll("[data-k]").forEach(b=>b.onclick=()=>{sel[b.dataset.k]=!sel[b.dataset.k];paint()});
$("next").onclick=()=>advance(false);$("timeless").onclick=()=>advance(true);$("prev").onclick=()=>move(-1);
document.addEventListener("keydown",e=>{
 if(e.target===$("note")){if(e.key==="Escape"){$("note").blur();e.preventDefault()}else if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();$("note").blur();advance(false)}return}
 if(e.metaKey||e.ctrlKey||e.altKey)return;
 const m={t:"time_sensitive",l:"location_dependent",p:"personal",c:"creative"}[e.key.toLowerCase()];
 if(m){sel[m]=!sel[m];paint()}else if(e.key==="Enter")advance(false);else if(e.key===" "){e.preventDefault();advance(true)}
 else if(e.key==="ArrowLeft")move(-1);else if(e.key==="ArrowRight")move(1);
 else if(e.key.toLowerCase()==="n"){e.preventDefault();$("note").focus()}});
init();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/rows":
            self._send(200, json.dumps(load()).encode(), "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/save":
            return self._send(404, b"not found", "text/plain")
        msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        r, i = msg["row"], msg["index"]
        with LOCK:
            rows = load()
            if rows[i]["id"] != r["id"]:  # never write a label onto the wrong question
                return self._send(409, b"id mismatch", "text/plain")
            for c in COLS:
                rows[i][c] = "1" if r[c] == "1" else "0"
            rows[i]["notes"] = r.get("notes", "")
            save(rows)
        self._send(200, b"ok", "text/plain")

    def log_message(self, *a):  # keep the terminal quiet
        pass


if __name__ == "__main__":
    print(f"Labelling {CSV.name}. Open http://127.0.0.1:8765  (Ctrl+C to stop; progress is saved)")
    ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
