# Two signals for maintenance review

Unusual behavior and likely service needs are different questions. This fleet study pairs an isolation forest for unexpected readings with a supervised classifier for a service event in the next seven days.

Of 240 later readings, the anomaly detector flags 11. The supervised model's average precision is 0.506 on this synthetic holdout.

## Run the example

Use Python 3.11 or 3.12 in a virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python maintenance.py
python maintenance.py example.json -o report.json
python -m unittest -v
```

[Sample input](example.json) · [Example output](result.json) · [Implementation](maintenance.py) · [Tests](test_maintenance.py)

## How it works

Use the deterministic generator or supply `rows` with the fields in `readings()`. Training stops seven days before the holdout so a future service label cannot reach across the split. The isolation forest learns a baseline distribution from training rows. Logistic regression estimates service probability from hours, temperature and vibration. The report ranks the ten highest probabilities with an anomaly flag alongside each.

## Interpretation and limits

The example has synthetic readings and independently simulated labels. The same units occur on both sides of the date split. Before evaluating on real events, account for repeated positive windows and validate against separate fleets. This exercise cannot diagnose vehicle faults.

Author · Cedric Singa
