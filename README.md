# Emergency Monitoring System - Assessment 2 (data analysis and machine learning)

Code and data for the final examination report "Emergency Monitoring System"
(ESP32 + MQTT + AI, Programming on Internet of Things, IT3-2404CS).

## Files

| File | What it is |
|---|---|
| `firmware/esp32_emergency_monitor.ino` | Part I ESP32 edge controller firmware (ADC sensor reads, median-of-3 filter, 2-sample confirmation, MQTT telemetry & relay actuation). |
| `emergency_ml_pipeline.py` | The whole analysis: data simulation, cleaning, episode-level split, EDA, three ML models + the fixed-threshold edge rule, metrics, confusion matrices, error analysis, all figures. |
| `emergency_sensor_dataset.csv` | The simulated sensor stream used in the report: 400 episodes x 120 s at 1 Hz = 48,000 rows. Columns: `episode_id, scenario, t_s, timestamp, water_leak_perc, gas_ppm, smoke_index, smoke_detected, threat_level`. Missing values are real blanks (lost packets). |
| `requirements.txt` | Python packages. |

## Data provenance

The data are **simulated**, not measured: the script generates the readings of the three sensors of the
Part-I ESP32 system (water probe, MQ-2 gas/smoke sensor, smoke module) with sensor gain error, offset,
noise, MQ-2 cross-sensitivity to smoke, benign disturbances (steam, cooking, dust), lost packets and ADC glitches.
`threat_level` (0 = Normal, 1 = Warning, 2 = Critical) is computed from the *true, noise-free* physical
quantities with fixed thresholds; the model only sees the noisy measurements.

## How to reproduce

```bash
pip install -r requirements.txt
python emergency_ml_pipeline.py --out outputs                      # regenerates data, tables and figures (about 1.5 min on 2 CPU cores)
python emergency_ml_pipeline.py --out outputs2 --data emergency_sensor_dataset.csv   # same analysis, reading the CSV
```

Everything is seeded (`SEED = 42`); versions used are written to `outputs/run_config.json`.
In Google Colab: upload the two files, run `!pip install -q -r requirements.txt` and `!python emergency_ml_pipeline.py --out outputs`.

## Leakage control (what the script does)

1. The split is by **episode** (70 % / 30 %, stratified by scenario) before anything is fitted.
2. Imputer and scaler are inside a scikit-learn `Pipeline`, so they are fitted on training folds only.
3. Hyper-parameters are tuned with 5-fold `GroupKFold` on the training episodes; the test episodes are used once.
4. Window features are causal (past samples of the same episode only); scenario name, episode id and time index are not features.
