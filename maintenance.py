"""Two signals for maintenance review."""

from random import Random
from math import exp
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def readings(seed):
    rng=Random(seed)
    for day in range(140):
        for vehicle in range(6):
            hours=(day+17*vehicle)%90
            vibration=rng.gauss(2+hours*.018,.45)
            temp=rng.gauss(85+hours*.06,3)
            risk=.03*hours+1.2*vibration+.09*(temp-85)-7
            yield {"day":day,"unit":f"V{vehicle}","hours":hours,"temperature":temp,
                   "vibration":vibration,"service_7d":int(rng.random()<1/(1+exp(-risk)))}


def analyze(data):
    rows=data["rows"] if "rows" in data else list(readings(data["seed"]))
    x=np.array([[r[k] for k in ("hours","temperature","vibration")] for r in rows])
    y=np.array([r["service_7d"] for r in rows])
    days=np.array([r["day"] for r in rows])
    train=days+7<data["test_day"]
    test=days>=data["test_day"]
    if (not np.isfinite(x).all() or any(set(y[mask])!={0,1} for mask in (train,test))):
        raise ValueError("Check readings, labels and cutoff")
    unusual=IsolationForest(random_state=data["seed"],contamination=.05).fit(x[train])
    classifier=make_pipeline(StandardScaler(),LogisticRegression()).fit(x[train],y[train])
    p=classifier.predict_proba(x[test])[:,1]
    anomaly=unusual.predict(x[test])==-1
    scores=[dict(day=r["day"],unit=r["unit"],risk=round(float(prob),4),unusual=bool(flag))
            for r,prob,flag in zip((v for v,m in zip(rows,test) if m),p,anomaly)]
    return dict(training=int(train.sum()),embargo=int((~(train|test)).sum()),testing=int(test.sum()),
                unusual=int(anomaly.sum()),roc_auc=round(float(roc_auc_score(y[test],p)),4),
                average_precision=round(float(average_precision_score(y[test],p)),4),
                review=sorted(scores,key=lambda a:-a["risk"])[:10])

def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=Path(__file__).with_name("example.json"))
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        report = analyze(payload)
        output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
    except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
