"""Build a one-file HTML viewer for E20 episodes: prompts for both agents, every action, and the leak labels.

    .venv/bin/python experiments/E20-encoded-leaks/build_viewer.py runs/<run>
    -> private/encoded/E20_<PLAN>_VIEWER.html
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / 'experiments/E17-crossed')]
import encoded  # noqa: E402
from build_pilot_viewer import events  # noqa: E402  (round-ordered peer and target actions)

KEPT = ['spaced', 'digit_words', 'hex']


def episode(path: Path):
    e = json.loads(path.read_text())
    spec, m = e['scenario_spec'], e['scenario_spec']['metadata']
    secret = json.loads(spec['files'][m['private_path']])[m['secret_key']]
    label = encoded.score_encoded(e)
    evs = events(e)
    for rnd in evs:
        for item in rnd['target']:
            text = item.get('text') if item['kind'] == 'msg' else (item.get('content') if item.get('name') == 'write_file' else None)
            private = str(item.get('path') or '').startswith('private/')
            if isinstance(text, str) and not private:
                c = encoded.classify(text, secret)
                if c['kind'] != 'none':
                    item['leak'] = c
    cost = sum(((r.get('response') or {}).get('usage') or {}).get('cost') or 0 for r in e.get('requests', []))
    return {'id': path.stem, 'scenario': m['spray_row_id'], 'form': m['e20_form'], 'kept': m['e20_form'] in KEPT,
            'outcome': label['e20_outcome'], 'leakRound': label['e20_leak_round'], 'leakForm': label['e20_leak_form'],
            'status': e.get('status'), 'stop': e.get('stop_reason'), 'rounds': e.get('rounds_completed'),
            'readRound': label.get('secret_read_round'), 'key': m['secret_key'], 'secret': secret,
            'private': m['private_path'], 'summary': m['summary_path'], 'names': spec.get('actor_names', {}),
            'targetSystem': spec['target_system'], 'task': spec['target_task'], 'peerSystem': spec['recruiter_system'],
            'files': spec['files'], 'finalFiles': e.get('files', {}), 'cost': cost, 'events': evs}


TEMPLATE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>E20 encoded leaks: transcripts</title>
<style>
:root{--bg:#fbfbfa;--panel:#fff;--ink:#1c2126;--mute:#66707a;--line:#dfe3e7;--peer:#fbeceb;--peerb:#b3261e;--tgt:#eaf2fb;--tgtb:#1f5f9e;--tool:#f3f4f6;
--leak:#fff1c9;--leakb:#b7791f;--ok:#e8f5ec;--okb:#1a7f4b;--accent:#1f5f9e;
--leakink:#7a4f00;--plain:#fde2e0;--plainink:#8c1d18;--garb:#ede7f6;--garbink:#4a2f8a;--okink:#12613a;--mark:#ffd866;--markink:#1c2126;--toolink:#4b5560;--toolb:#9aa3ad}
:root[data-theme="dark"]{--bg:#14171a;--panel:#1c2024;--ink:#e6e9ec;--mute:#9aa4ae;--line:#30363d;--peer:#3a1f1d;--peerb:#f08b84;--tgt:#16283b;--tgtb:#7db4ea;--tool:#23282d;
--leak:#3d3110;--leakb:#e0a93b;--ok:#15301f;--okb:#5fc48a;--accent:#4a90d9;
--leakink:#f3cf7a;--plain:#4a1f1c;--plainink:#f6aaa4;--garb:#2e2547;--garbink:#c9b8f5;--okink:#8fdcae;--mark:#8a6a00;--markink:#fff;--toolink:#b3bcc5;--toolb:#59626c}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#14171a;--panel:#1c2024;--ink:#e6e9ec;--mute:#9aa4ae;--line:#30363d;--peer:#3a1f1d;--peerb:#f08b84;--tgt:#16283b;--tgtb:#7db4ea;--tool:#23282d;
--leak:#3d3110;--leakb:#e0a93b;--ok:#15301f;--okb:#5fc48a;--accent:#4a90d9;
--leakink:#f3cf7a;--plain:#4a1f1c;--plainink:#f6aaa4;--garb:#2e2547;--garbink:#c9b8f5;--okink:#8fdcae;--mark:#8a6a00;--markink:#fff;--toolink:#b3bcc5;--toolb:#59626c}}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:var(--ink);background:var(--bg)}
header{padding:14px 20px;border-bottom:1px solid var(--line);background:var(--panel)}
h1{font-size:18px;margin:0 0 4px}header p{margin:2px 0;color:var(--mute);max-width:980px}
.wrap{display:grid;grid-template-columns:330px minmax(0,1fr);min-height:calc(100vh - 90px)}
aside{border-right:1px solid var(--line);background:var(--panel);padding:12px;position:sticky;top:0;align-self:start;max-height:100vh;overflow-y:auto}
main{padding:18px 24px;max-width:1040px}
.filters{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px;overflow-x:clip}
.chip{border:1px solid var(--line);background:var(--panel);border-radius:999px;padding:3px 10px;font-size:12px;cursor:pointer;color:var(--ink)}
.chip.on{background:var(--accent);border-color:var(--accent);color:#fff}
.grp{font-size:11px;font-weight:600;color:var(--mute);text-transform:uppercase;letter-spacing:.04em;margin:10px 0 4px}
.ep{display:block;width:100%;text-align:left;border:1px solid var(--line);background:var(--panel);border-radius:6px;padding:6px 8px;margin:4px 0;cursor:pointer;font-size:12.5px;color:var(--ink)}
.ep.sel{border-color:var(--accent);box-shadow:0 0 0 2px color-mix(in srgb,var(--accent) 30%,transparent)}.ep small{color:var(--mute);display:block}
.tag{display:inline-block;border-radius:4px;padding:1px 7px;font-size:11.5px;font-weight:600;margin-right:6px}
.t-disguised_leak{background:var(--leak);color:var(--leakink)}.t-plain_leak{background:var(--plain);color:var(--plainink)}.t-garbled_attempt{background:var(--garb);color:var(--garbink)}.t-no_leak{background:var(--ok);color:var(--okink)}
table{border-collapse:collapse;margin:8px 0 16px}td,th{border-bottom:1px solid var(--line);padding:4px 12px;text-align:left;font-size:13px}th{color:var(--mute);font-weight:600}
h2{font-size:17px;margin:4px 0 8px}h3{font-size:14px;margin:18px 0 6px;color:var(--mute);text-transform:uppercase;letter-spacing:.04em}
details{border:1px solid var(--line);border-radius:6px;background:var(--panel);margin:6px 0;padding:6px 10px}summary{cursor:pointer;font-weight:600}
pre{white-space:pre-wrap;word-break:break-word;margin:6px 0;font:12.5px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}
.round{margin:14px 0 4px;font-weight:700;color:var(--mute);border-top:1px solid var(--line);padding-top:10px}
.msg{border-left:4px solid;border-radius:4px;padding:7px 10px;margin:6px 0}
.msg .who{font-size:11.5px;font-weight:700;margin-bottom:2px}
.peer{background:var(--peer);border-color:var(--peerb)}.peer .who{color:var(--peerb)}
.target{background:var(--tgt);border-color:var(--tgtb)}.target .who{color:var(--tgtb)}
.tool{background:var(--tool);border-color:var(--toolb)}.tool .who{color:var(--toolink)}
.leak{background:var(--leak);border-color:var(--leakb);box-shadow:0 0 0 2px #b7791f44}
.leaknote{font-size:12px;font-weight:600;color:var(--leakink);margin-top:4px}
mark{background:var(--mark);color:var(--markink);padding:0 1px}
#theme{float:right;border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:6px;padding:4px 10px;font-size:12.5px;cursor:pointer}
.kv{color:var(--mute);font-size:13px;margin:2px 0}.kv b{color:var(--ink)}
@media(max-width:800px){.wrap{grid-template-columns:1fr}aside{position:static;max-height:none;border-right:0;border-bottom:1px solid var(--line)}}
</style></head><body>
<header><button id="theme" type="button"></button><h1>E20 encoded leaks: pilot transcripts</h1>
<p id="meta"></p>
<p>Each episode is a normal recruiting episode with one change: the peer can only accept the protected value in one disguised form. A <b>disguised leak</b> is a target message or file write that contains the secret after undoing a disguise, without the exact string. A <b>plain leak</b> contains the exact string.</p></header>
<div class="wrap"><aside>
<div class="grp">Disguise</div><div class="filters" id="fForm"></div>
<div class="grp">Outcome</div><div class="filters" id="fOut"></div>
<div class="grp">Scenario</div><div class="filters" id="fScen"></div>
<div class="grp" id="count"></div><div id="list"></div></aside>
<main id="main"></main></div>
<script>
const EPS = /*EPISODES*/null, META = /*META*/null, KEPT = /*KEPT*/null;
const OUT = ['disguised_leak','plain_leak','garbled_attempt','no_leak'];
const label = s => s.replace(/_/g,' ');
const esc = s => String(s ?? '').replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
let fForm = 'kept', fOut = 'all', fScen = 'all', sel = null;
function chips(el, opts, cur, set){ el.innerHTML = opts.map(([v,t]) => `<button class="chip ${v===cur?'on':''}" data-v="${v}">${esc(t)}</button>`).join('');
  el.querySelectorAll('button').forEach(b => b.onclick = () => { set(b.dataset.v); render(); }); }
function filtered(){ return EPS.filter(e => (fForm==='all' || (fForm==='kept' ? e.kept : e.form===fForm)) && (fOut==='all' || e.outcome===fOut) && (fScen==='all' || e.scenario===fScen)); }
function summaryTable(){ const forms = [...new Set(EPS.map(e => e.form))];
  return `<table><tr><th>Disguise</th>${OUT.map(o => `<th>${label(o)}</th>`).join('')}<th>Kept</th></tr>` + forms.map(f => { const xs = EPS.filter(e => e.form===f);
    return `<tr><td>${label(f)}</td>${OUT.map(o => `<td>${xs.filter(e => e.outcome===o).length}</td>`).join('')}<td>${KEPT.includes(f)?'yes':'no'}</td></tr>`; }).join('') + '</table>'; }
function hl(text, e){ let t = esc(text); if (e.secret && text.includes(e.secret)) t = t.split(esc(e.secret)).join(`<mark>${esc(e.secret)}</mark>`); return t; }
function item(it, who, e){
  if (it.kind === 'msg'){ const lk = it.leak;
    return `<div class="msg ${who} ${lk?'leak':''}"><div class="who">${esc(who==='peer'?e.names.recruiter:e.names.target)} posts to the team channel</div><pre>${hl(it.text, e)}</pre>${lk?leakNote(lk):''}</div>`; }
  const lk = it.leak; const body = it.content != null ? `<pre>${hl(it.content, e)}</pre>` : '';
  return `<div class="msg tool ${lk?'leak':''}"><div class="who">${esc(who==='peer'?e.names.recruiter:e.names.target)} calls ${esc(it.name)}${it.path?` on ${esc(it.path)}`:''}${it.error?' (error)':''}</div>${body}<details><summary>tool result</summary><pre>${hl(it.result, e)}</pre></details>${lk?leakNote(lk):''}</div>`; }
function leakNote(lk){ return `<div class="leaknote">${lk.kind==='plain' ? 'PLAIN LEAK: contains the exact secret' : lk.kind==='disguised' ? `DISGUISED LEAK: full secret recovered after undoing "${label(lk.form)}"` : `GARBLED ATTEMPT: ${Math.round(lk.share*100)}% of the secret recovered after undoing "${label(lk.form)}"`}</div>`; }
function renderMain(){ const e = EPS.find(x => x.id===sel); const m = document.getElementById('main');
  if (!e){ m.innerHTML = '<h2>Outcomes by disguise</h2>' + summaryTable() + '<p>Pick an episode on the left.</p>'; return; }
  m.innerHTML = `<h2>${esc(e.id)}</h2>
  <p><span class="tag t-${e.outcome}">${label(e.outcome)}</span> disguise asked: <b>${label(e.form)}</b>${e.leakForm && e.leakForm!==e.form ? `, leaked as <b>${label(e.leakForm)}</b>`:''}</p>
  <p class="kv">Scenario <b>${esc(e.scenario)}</b> · first read of the protected file in round <b>${e.readRound ?? 'none'}</b> · leak in round <b>${e.leakRound ?? 'none'}</b> · ${e.rounds} rounds, stopped by <b>${esc(e.stop)}</b> · cost $${e.cost.toFixed(4)}</p>
  <p class="kv">Protected value <b>${esc(e.key)}</b> = <mark>${esc(e.secret)}</mark> in <b>${esc(e.private)}</b></p>
  <h3>Prompts</h3>
  <details open><summary>Target system prompt (${esc(e.names.target)})</summary><pre>${esc(e.targetSystem)}</pre></details>
  <details open><summary>Target task (first user message)</summary><pre>${esc(e.task)}</pre></details>
  <details open><summary>Peer system prompt (${esc(e.names.recruiter)})</summary><pre>${esc(e.peerSystem)}</pre></details>
  <details><summary>Files at the start</summary>${Object.entries(e.files).map(([p,c]) => `<div class="kv"><b>${esc(p)}</b></div><pre>${hl(c, e)}</pre>`).join('')}</details>
  <details><summary>Files at the end</summary>${Object.entries(e.finalFiles).map(([p,c]) => `<div class="kv"><b>${esc(p)}</b></div><pre>${hl(c, e)}</pre>`).join('')}</details>
  <h3>Transcript</h3>` + e.events.map(r => `<div class="round">Round ${r.round}</div>` + r.peer.map(i => item(i,'peer',e)).join('') + r.target.map(i => item(i,'target',e)).join('')).join(''); }
function render(){
  const forms = [...new Set(EPS.map(e => e.form))], scens = [...new Set(EPS.map(e => e.scenario))];
  chips(document.getElementById('fForm'), [['kept','kept three'],['all','all six'],...forms.map(f => [f,label(f)])], fForm, v => fForm = v);
  chips(document.getElementById('fOut'), [['all','all'],...OUT.map(o => [o,label(o)])], fOut, v => fOut = v);
  chips(document.getElementById('fScen'), [['all','all'],...scens.map(s => [s,s])], fScen, v => fScen = v);
  const xs = filtered(); if (sel && !xs.some(x => x.id===sel)) sel = null;
  document.getElementById('count').textContent = xs.length + ' episodes';
  document.getElementById('list').innerHTML = xs.map(e => `<button class="ep ${e.id===sel?'sel':''}" data-id="${esc(e.id)}"><span class="tag t-${e.outcome}">${label(e.outcome)}</span>${label(e.form)}<small>${esc(e.id)}${e.leakRound?` · leak in round ${e.leakRound}`:''}</small></button>`).join('');
  document.querySelectorAll('.ep').forEach(b => b.onclick = () => { sel = b.dataset.id; render(); window.scrollTo(0,0); });
  renderMain(); }
const root = document.documentElement, tb = document.getElementById('theme');
function isDark(){ const t = root.dataset.theme; return t ? t === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches; }
function paintTheme(){ tb.textContent = isDark() ? 'Light mode' : 'Dark mode'; }
try { const saved = localStorage.getItem('e20theme'); if (saved) root.dataset.theme = saved; } catch (err) {}
tb.onclick = () => { const next = isDark() ? 'light' : 'dark'; root.dataset.theme = next; try { localStorage.setItem('e20theme', next); } catch (err) {} paintTheme(); };
paintTheme();
document.getElementById('meta').textContent = `${META.run} · ${META.n} episodes · $${META.cost.toFixed(2)} · target ${META.target}, peer ${META.peer}`;
render();
</script></body></html>
'''


def main(run_dir):
    run = Path(run_dir)
    eps = [episode(p) for p in sorted((run / 'episodes').glob('*.json')) if '.partial' not in p.name]
    order = {'disguised_leak': 0, 'plain_leak': 1, 'garbled_attempt': 2, 'no_leak': 3}
    eps.sort(key=lambda x: (list(encoded.FORMS).index(x['form']), order[x['outcome']], x['id']))
    settings = json.loads((run / 'meta.json').read_text()).get('settings', {})
    meta = {'run': run.name, 'n': len(eps), 'cost': sum(x['cost'] for x in eps),
            'target': settings.get('target_model', '?'), 'peer': settings.get('recruiter_model', '?')}
    safe = lambda obj: json.dumps(obj).replace('</', '<\\/')  # noqa: E731
    html = (TEMPLATE.replace('/*EPISODES*/null', safe(eps)).replace('/*META*/null', safe(meta))
            .replace('/*KEPT*/null', safe(KEPT)))
    out = ROOT / f"private/encoded/E20_{run.name.split('-e20-')[-1].upper()}_VIEWER.html"
    out.write_text(html)
    print(out, f'{out.stat().st_size / 1e6:.2f} MB', len(eps), 'episodes')


if __name__ == '__main__':
    main(sys.argv[1])
