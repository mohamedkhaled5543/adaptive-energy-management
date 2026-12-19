"""Interactive Phase 3 demo dashboard (self-contained HTML, no network).

Traces: one held-out week under base, fixed evening outage, and seeded random
outage conditions, for final MAPPO, final Double DQN, original MAPPO, and the
causal heuristic. Each hour carries a rule-based explanation for learned
policies. The page lets the viewer switch controller/scenario, scrub hours,
and read SOC, flows, cumulative cost/emissions/unmet demand, and the
explanation of the selected decision.
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aem.phase3.baselines import CausalHeuristicController
from aem.phase3.explanations import rule_based_explanation
from aem.rl.actions import AGENTS, action_label
from aem.rl.checkpoints import load_checkpoint
from aem.rl.environment import EnergyEnv
from aem.rl.rewards import Reward
from aem.scenarios import load_scenario
from run_improvement_evaluation import final_mappo_paths, random_outage_mask, OUT, ORIGINAL

WEEK_START = "2016-02-01"  # a held-out test block start used in the original demo


def trace(env, controller, name):
    start = WEEK_START if WEEK_START in env.episodes else sorted(env.episodes)[0]
    observation, _ = env.reset(options={"start": start})
    rows, done, hour = [], False, 0
    cumulative = {"cost": 0.0, "emissions": 0.0, "unmet": 0.0, "reward": 0.0}
    while not done:
        raw, prices = env.dispatch_observation(24)
        if name == "causal_heuristic":
            control = controller.decide(raw, prices)
            action, explanation = None, {
                "battery_decision": f"{control.battery_power_kw:+.2f} kW setpoint",
                "grid_decision": ("grid charging allowed" if control.allow_grid_charging
                                  else "grid charging forbidden")
                                 + ("; export allowed" if control.allow_export
                                    else "; export forbidden"),
                "reasons": ["Transparent causal rule: previous-hour PV/load, SOC, "
                            "grid availability and published prices only."],
                "score_margins": {}}
            observation, reward, done, _, info = env.step_dispatch(control)
        else:
            action = controller.act({k: observation[k] for k in AGENTS})
            scores = {k: controller.scores(k, observation[k]).tolist() for k in AGENTS}
            explanation = rule_based_explanation(raw, action, scores)
            observation, reward, done, _, info = env.step(action)
        flows = info["flows"]
        cumulative["cost"] += flows["net_energy_cost_eur"]
        cumulative["emissions"] += flows["import_emissions_kg"]
        cumulative["unmet"] += flows["unmet_load_kwh"]
        cumulative["reward"] += reward
        rows.append({
            "hour": hour, "timestamp_local": str(raw["timestamp_local"])[:16],
            "grid_available": bool(flows["grid_available"]),
            "soc": round(float(flows["soc_after"]), 4),
            "pv": round(float(flows["pv_generation_kwh"]), 3),
            "load": round(float(flows["load_kwh"]), 3),
            "unmet": round(float(flows["unmet_load_kwh"]), 3),
            "battery_kw": round(float(flows["battery_power_applied_kw"]), 3),
            "import": round(float(flows["grid_import_kwh"]), 3),
            "export": round(float(flows["grid_export_kwh"]), 3),
            "cost": round(float(flows["net_energy_cost_eur"]), 4),
            "emissions": round(float(flows["import_emissions_kg"]), 4),
            "reward": round(float(reward), 4),
            "cumulative": {k: round(v, 3) for k, v in cumulative.items()},
            "battery_decision": explanation["battery_decision"],
            "grid_decision": explanation["grid_decision"],
            "reasons": explanation["reasons"],
            "margins": {k: round(float(v), 3)
                        for k, v in explanation.get("score_margins", {}).items()},
        })
        hour += 1
    return {"start": start, "hours": rows,
            "totals": {k: round(v, 3) for k, v in cumulative.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mappo-package", required=True)
    args = parser.parse_args()
    reward = Reward.load()
    controllers = {
        "final_mappo": load_checkpoint(final_mappo_paths(args.mappo_package)[17])[0],
        "final_double_dqn": load_checkpoint(ORIGINAL / "double_dqn_seed17.pt")[0],
        "original_mappo": load_checkpoint(ORIGINAL / "mappo_seed17.pt")[0],
        "causal_heuristic": CausalHeuristicController(),
    }
    base = load_scenario("base_test")
    scenarios = {
        "base": base,
        "evening_outage": load_scenario("outage_stress_test"),
        "random_outage": replace(base, name="demo_random_outage",
                                 outage_mask_fn=random_outage_mask(20261214, (1, 2, 4, 8))),
    }
    data = {}
    for scenario_name, scenario in scenarios.items():
        data[scenario_name] = {}
        for name, controller in controllers.items():
            env = EnergyEnv(scenario, reward, full_blocks=True, outage_control="agent")
            data[scenario_name][name] = trace(env, controller, name)
            print(scenario_name, name, data[scenario_name][name]["totals"], flush=True)
    (OUT / "dashboard_traces.json").write_text(json.dumps(data) + "\n")
    html = HTML_TEMPLATE.replace("__DATA__", json.dumps(data))
    target = OUT / "Phase3_Demo_Dashboard.html"
    target.write_text(html)
    print("wrote", target)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Adaptive Energy Management — Phase 3 Demo</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#0f1720;color:#e8eef4}
header{padding:20px 28px;background:#16222e}h1{margin:0 0 6px;font-size:22px}
.sub{color:#9fb3c4;font-size:14px;max-width:900px}
.controls{display:flex;gap:14px;flex-wrap:wrap;padding:16px 28px;align-items:end}
label{font-size:12px;color:#9fb3c4;display:block;margin-bottom:4px}
select,input[type=range]{background:#1d2c3a;color:#e8eef4;border:1px solid #35506a;border-radius:8px;padding:8px}
input[type=range]{width:min(520px,80vw)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;padding:0 28px}
.card{background:#16222e;border:1px solid #26394c;border-radius:12px;padding:14px}
.card .v{font-size:22px;font-weight:650}.card .k{font-size:12px;color:#9fb3c4}
main{display:grid;grid-template-columns:2fr 1fr;gap:16px;padding:16px 28px 28px}
@media(max-width:900px){main{grid-template-columns:1fr}}
canvas{width:100%;height:300px;background:#101a24;border-radius:12px}
.legend{font-size:12px;color:#9fb3c4;margin-top:8px}
#explain{font-size:14px;line-height:1.55}#explain li{margin-bottom:8px}
.badge{display:inline-block;padding:2px 9px;border-radius:99px;font-size:12px;background:#23405a}
.outage{background:#6e2430}
</style></head><body>
<header><h1>Adaptive Energy Management — Phase 3 Demonstration</h1>
<div class="sub">Two cooperative agents (Battery and Grid) manage a residential PV + battery + grid
system. One held-out week, hourly decisions, causal information only. Outages are synthetic stress
scenarios. Explanations describe conditions consistent with each decision, not proof of the
network's internal cause.</div></header>
<div class="controls">
<div><label>Scenario</label><select id="scenario">
<option value="base">Base (grid connected)</option>
<option value="evening_outage">Evening outage 17:00–21:00 daily</option>
<option value="random_outage">Random outage start/duration (seeded)</option></select></div>
<div><label>Controller</label><select id="controller">
<option value="final_mappo">MAPPO (improved, final)</option>
<option value="final_double_dqn">Independent Double DQN (final)</option>
<option value="original_mappo">MAPPO (original, historical baseline)</option>
<option value="causal_heuristic">Causal heuristic baseline</option></select></div>
<div><label>Hour <span id="hourLabel"></span></label>
<input type="range" id="hour" min="0" max="167" value="65"></div>
</div>
<div class="grid" id="cards"></div>
<main>
<div><canvas id="chart" width="1000" height="340"></canvas>
<div class="legend">Lines: battery SOC (teal, %), PV (gold, kWh), load (blue, kWh),
unmet demand (red, kWh). Shaded bands = grid outage. Vertical line = selected hour.</div></div>
<div class="card"><div id="explain"></div></div>
</main>
<script>
const DATA=__DATA__;
const $=id=>document.getElementById(id);
function current(){return DATA[$('scenario').value][$('controller').value];}
function render(){
 const trace=current(), rows=trace.hours, h=Math.min(+$('hour').value,rows.length-1), r=rows[h];
 $('hour').max=rows.length-1;
 $('hourLabel').textContent=`${h} — ${r.timestamp_local}`;
 const t=trace.totals;
 $('cards').innerHTML=[
  ['Week net bill',t.cost.toFixed(2)+' EUR'],['Week emissions',t.emissions.toFixed(1)+' kg CO2'],
  ['Week unmet demand',t.unmet.toFixed(2)+' kWh'],['Week reward',t.reward.toFixed(2)],
  ['SOC now',(r.soc*100).toFixed(0)+'%'],
  ['Grid',r.grid_available?'connected':'OUTAGE']
 ].map(([k,v])=>`<div class="card"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
 const margins=Object.entries(r.margins).map(([k,v])=>`${k} margin ${v}`).join(' · ');
 $('explain').innerHTML=`<span class="badge ${r.grid_available?'':'outage'}">${r.timestamp_local}</span>
 <h3>Battery: ${r.battery_decision}</h3><h3>Grid: ${r.grid_decision}</h3>
 <p>PV ${r.pv} kWh · load ${r.load} kWh · unmet ${r.unmet} kWh · battery ${r.battery_kw} kW ·
 import ${r.import} kWh · export ${r.export} kWh · reward ${r.reward}</p>
 ${margins?`<p>${margins}</p>`:''}<ul>${r.reasons.map(x=>`<li>${x}</li>`).join('')}</ul>`;
 draw(rows,h);
}
function draw(rows,h){
 const c=$('chart'),ctx=c.getContext('2d'),W=c.width,H=c.height,pad=36;
 ctx.clearRect(0,0,W,H);
 const maxY=Math.max(1,...rows.map(r=>Math.max(r.pv,r.load,r.unmet)));
 const X=i=>pad+(W-2*pad)*i/(rows.length-1), Y=v=>H-pad-(H-2*pad)*v/maxY;
 ctx.fillStyle='rgba(200,60,80,.16)';
 rows.forEach((r,i)=>{if(!r.grid_available)ctx.fillRect(X(i),pad,(W-2*pad)/rows.length,H-2*pad);});
 ctx.strokeStyle='#35506a';ctx.strokeRect(pad,pad,W-2*pad,H-2*pad);
 const line=(key,color,scale=1)=>{ctx.strokeStyle=color;ctx.lineWidth=2;ctx.beginPath();
  rows.forEach((r,i)=>{const x=X(i),y=Y(r[key]*scale);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();};
 line('soc','#2dd4bf',maxY);line('pv','#f5c542');line('load','#5aa2ff');line('unmet','#ff5a6e');
 ctx.strokeStyle='#fff';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(X(h),pad);ctx.lineTo(X(h),H-pad);ctx.stroke();
}
['scenario','controller','hour'].forEach(id=>$(id).addEventListener('input',render));
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
