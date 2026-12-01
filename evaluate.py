import csv, glob, json, datetime as dt
from collections import defaultdict
from statistics import mean
from zoneinfo import ZoneInfo

UTC, SE = dt.timezone.utc, ZoneInfo("Europe/Stockholm")
now = dt.datetime.now(UTC)
lm = now.astimezone(SE).replace(hour=0, minute=0, second=0, microsecond=0)
since = int((lm - dt.timedelta(days=1)).timestamp())   # från gårdagens midnatt

def ts_of(t):
    return int(dt.datetime.fromisoformat(t).timestamp())

actual = {}
with open("data/prices.csv", newline="") as f:
    for r in csv.DictReader(f):
        ts = int(r["ts"])
        if ts >= since and r["se3"]:
            actual[ts] = float(r["se3"])

with open("forecast.json") as f:
    cur = json.load(f)
rate = cur.get("rate", 11.0)
for t, p, k in zip(cur["time"], cur["price"], cur["known"]):
    if k and ts_of(t) >= since:
        actual[ts_of(t)] = p            # inklusive morgondagens priser

fc = {}                                 # senaste prognos där timmen ännu var okänd
for path in sorted(glob.glob("history/*.json")):
    with open(path) as f:
        s = json.load(f)
    lo, hi = s.get("lo", s["price"]), s.get("hi", s["price"])
    for t, p, k, a, b in zip(s["time"], s["price"], s["known"], lo, hi):
        if not k and ts_of(t) >= since:
            fc[ts_of(t)] = (p, a, b)

times, act, prog, los, his = [], [], [], [], []
perday = defaultdict(list)
for ts in sorted(set(actual) | set(fc)):
    times.append(dt.datetime.fromtimestamp(ts, UTC).isoformat())
    act.append(actual.get(ts))
    p = fc.get(ts)
    prog.append(p[0] if p else None)
    los.append(p[1] if p else None)
    his.append(p[2] if p else None)
    if p and ts in actual:
        day = dt.datetime.fromtimestamp(ts, UTC).astimezone(SE).date().isoformat()
        perday[day].append(abs(p[0] - actual[ts]))

allv = [x for v in perday.values() for x in v]
out = {"generated": now.isoformat(timespec="seconds"), "rate": rate,
       "mae_ore": round(mean(allv) * rate / 10, 1) if allv else None,
       "days": [{"day": d, "mae_ore": round(mean(v) * rate / 10, 1), "hours": len(v)}
                for d, v in sorted(perday.items())],
       "time": times, "actual": act, "forecast": prog, "lo": los, "hi": his}
with open("eval.json", "w") as f:
    json.dump(out, f)
print("Utvärdering:", len(times), "timmar,", len(allv), "med både prognos och facit, MAE öre/kWh:", out["mae_ore"])