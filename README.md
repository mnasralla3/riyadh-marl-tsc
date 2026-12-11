# Fault-tolerant, fairness-aware multi-agent RL for traffic signal control: Olaya corridor, Riyadh

Code, networks, demand, trained models and every per-run result for the paper

> M. M. Nasralla, *Fault-Tolerant, Fairness-Aware and Communication-Efficient Multi-Agent Reinforcement Learning for Traffic Signal Control under Degraded Sensing*, submitted to Computer Modeling in Engineering & Sciences (CMES).

Each of the 33 signals in a 3 km × 3 km SUMO model of the Olaya business district of Riyadh is a learning agent. A shared policy scores the green phases from per-phase features (including the share of working detectors and the detector-free time since the phase was last served), decides through a learned gate whether to broadcast a short status message to up to four neighbours over a V2X channel, and reads received messages through attention that is told each message's age. Training randomises detector dropout, count noise, V2X latency and packet loss; the reward penalises phase starvation (fairness).

## Demos

**Imported 90 s programmes vs. the learned controller, peak hour (real SUMO run).** The same vehicles and seed in both panels; blue vehicles are moving, orange are stopped; teal lines are V2X messages, which the learned gate sends rarely. Full 51 s video with the network and model introduction and the results card: [`media/olaya_marl_vs_fixed_time.mp4`](media/olaya_marl_vs_fixed_time.mp4).

![Imported programmes vs. MARL on the Olaya corridor](media/demo_simulation.gif)

**System model.** One agent per signalised intersection; messages can be sent, delayed or lost, or held back by the send gate; one failed detector. The motion in this clip is illustrative (it does not come from the trained policy). Video: [`media/olaya_system_model.mp4`](media/olaya_system_model.mp4); still figure: [`media/system_model_illustrated.png`](media/system_model_illustrated.png).

![Illustrated system model](media/demo_system_model.gif)

**Watch it live in SUMO.** With the environment below installed:

```bash
python watch.py proposed peak        # the trained controller, peak-hour test demand
python watch.py fixed peak           # the imported 90 s programmes
python watch.py proposed peak 0.3    # with 30 % of detectors failed
```

In the SUMO window, *Locate → Traffic Lights* (Shift+T) jumps to a signal; the *Delay* box sets the speed. On macOS the SUMO GUI may need [XQuartz](https://www.xquartz.org). `python demo/record_runs.py` re-records the two runs and renders the comparison video.

## Additional evaluations

`revision_eval.py` runs the evaluations added after review; results go to `results/eval_rev.jsonl`, and `make_figures.py`
merges them into `results/eval_combined_rev.csv` and `results/table_summary_rev.csv`.

| Group | What it runs |
|---|---|
| `rerun` | every controller of Table 2 again, adding teleport counts and 99th-percentile delay (other metrics reproduce the original runs exactly) |
| `fixed_opt` | Webster fixed-time plans with coordinated offsets (`net/plans/`, built from training demand with SUMO's `tlsCycleAdaptation.py` and `tlsCoordinator.py`) |
| `act1s_tune`, `act1s` | gap-based actuated control on the shared detectors at 1 s resolution, tuned on two training files (`results/act1s_best.json`) |
| `stuck` | undetected faults: 30 % of detectors freeze at a random time without a fault flag |
| `nomsg` | every broadcast lost at test time |
| `ippo_rand` | independent PPO trained with the same randomised impairments (`models/ippo_rand_s*`, config `ippo_rand` in `run_all.py`) |

```bash
python revision_eval.py rerun fixed_opt act1s_tune     # then: act1s stuck nomsg ippo_rand
python make_figures.py
```

## Contents

| Path | What it is |
|---|---|
| `build_network.py` | Builds the corridor from the Riyadh base network: 3 km × 3 km cut, split of two OSM-merged signal groups, programmes rebuilt (90 s fixed-time; actuated copy) |
| `make_routes.py` | Training (5 levels × 4 seeds, 30 min) and test (low, medium, high, peak × 3 held-out seeds, 60 min) demand |
| `env.py` | Multi-agent SUMO environment: phase-level observation, detector faults, count noise, V2X channel (latency, loss), safety layer, Max-Pressure and shared-detector actuated baselines |
| `marl.py` | Shared-parameter MAPPO-style learner: phase encoder, message attention with age, Bernoulli send gate, centralised critic, PPO training |
| `evaluate.py` | One evaluation episode → delay, 95th-percentile delay, worst wait, Gini, vehicles left, messages, gate diagnostics |
| `run_all.py` | Trains all 7 configurations × 3 seeds (300 episodes) |
| `eval_all.py`, `eval2.py` | Round 1 and round 2 evaluations (round 2: sampled broadcasts at test time, 600-episode variant) |
| `tune_actuated.py`, `eval_act_tuned.py` | Tuning (training demand only) and evaluation of the shared-detector actuated controller |
| `watch.py` | Opens the SUMO GUI and runs the trained controller, the imported programmes or Max-Pressure, optionally with failed detectors |
| `demo/` | `record_runs.py` and `render_simulation_video.py` (comparison video from SUMO runs), `system_model_scene.py` (illustrated system model, still and animation) |
| `media/` | Demo videos, GIF previews and the illustrated system-model figure |
| `revision_eval.py` | Additional evaluations (see above) |
| `make_figures.py` | Rebuilds the combined and summary tables (`results/*_rev.csv` include the additional evaluations) and the map, comparison, robustness, communication and training-curve figures from the raw results |
| `net/` | `corridor_v2.net.xml` (imported programmes), `corridor_v2_act.net.xml` (actuated), `routes/` demand files, `plans/` optimised fixed-time plans |
| `models/<run>/` | Final checkpoint (`ep300.pt`; `ep600.pt` for `main_*`) and training log of each run |
| `results/` | Raw per-run results (`*.jsonl`), the combined table and the summary table used in the paper |
| `paper/figures/` | The figures as published in the manuscript |

Run names: `proposed` (λ = 0.01, β = 0.5, randomised training), `ippo` (independent PPO), `fullcomm` (always communicate), `abl_lam0` / `abl_lam05` (broadcast price 0 / 0.05), `abl_nofair` (β = 0), `abl_norand` (no impairment randomisation), `main` (λ = 0 trained to 600 episodes); `_s0`–`_s2` are training seeds.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install --no-compile -r requirements.txt   # --no-compile avoids a SUMO tools syntax check on Python < 3.12

# optional: rebuild the network and demand (the outputs are already in net/)
python build_network.py path/to/riyadh_osmsignals.net.xml.gz   # base network: github.com/mnasralla3/riyadh-ed-ambulance-sim
python make_routes.py

# train every configuration (about 1.5 h on a 4-core laptop) and evaluate
PAR=4 python run_all.py && python eval_all.py && python eval2.py
python tune_actuated.py && python eval_act_tuned.py

# tables and figures from the raw results (no simulation needed)
python make_figures.py
```

Evaluate one released model on one test scenario, with 30 % of detectors failed:

```bash
python evaluate.py models/proposed_s0/ep300.pt net/routes/test_L3_s0.rou.xml 1 0.3 0 0 0
# arguments: model, routes, seed, detector-failure probability, noise, V2X latency (steps of 5 s), packet loss
```

Classical baselines: `python evaluate.py fixed|actuated|maxpressure|actuated_det <routes> 1`.

## Main results (12 held-out test scenarios)

| Controller | Mean delay (s) | 99th pct. (s) | Worst wait (s) | Messages /agent/min | Δ delay, 30 % detectors failed (s) | Δ delay, 30 % stuck, not flagged (s) |
|---|---|---|---|---|---|---|
| Imported programmes (90 s, uncoordinated) | 223.7 | 1744 | 2336 | 0 | – | – |
| Fixed-time (Webster, coordinated) | 64.0 | 421 | 503 | 0 | – | – |
| Max-Pressure | 162.1 | 1625 | 2530 | 0 | +99.8 | +61.1 |
| Actuated (SUMO, intact detectors) | 49.7 | 227 | 343 | 0 | n/a | n/a |
| Actuated (shared detectors, 1 s) | 135.6 | 1694 | 2434 | 0 | +23.2 | +50.5 |
| Independent PPO | 63.8 | 468 | 700 | 0 | +17.9 | +4.1 |
| Independent PPO + randomisation | 62.3 | 393 | 553 | 0 | −0.5 | +0.1 |
| Always-communicate | 60.8 | 340 | 460 | 12.0 | −1.6 | −1.1 |
| **Proposed** | 55.2 | 248 | 299 | 0.07 | +2.6 | +1.7 |

Learned methods: mean of three training seeds. Δ delay is measured on the medium and peak scenarios; fixed-time plans read no
detectors. Only SUMO's actuated control is significantly better than the proposed controller on mean delay (Wilcoxon *p* = 0.027);
differences among the learned controllers are not significant. Full results, including ablations, teleports and the range across
seeds, are in `results/table_summary_rev.csv` and `results/eval_combined_rev.csv`.

## Software

SUMO 1.29.0 (`eclipse-sumo`, `libsumo`), Python 3.9–3.13, PyTorch 2.5–2.8, NumPy, pandas, Matplotlib.

## Licence and data

Code: MIT licence (see `LICENSE`). The road network is derived from OpenStreetMap (© OpenStreetMap contributors) and is available under the Open Database License (ODbL); the derived files in `net/` keep that licence.

## Citation

If you use this code, please cite the paper above (full reference to be added on publication).
