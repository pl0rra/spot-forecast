import html, json, re, urllib.request, datetime as dt
from zoneinfo import ZoneInfo

SE, UTC = ZoneInfo("Europe/Stockholm"), dt.timezone.utc
WD = ["måndag", "tisdag", "onsdag", "torsdag", "fredag", "lördag", "söndag"]
REG = {"wind_se3": "SE3", "wind_se_north": "norra Sverige",
       "wind_dk": "Danmark", "wind_de": "Tyskland"}
MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "maj": 5, "jun": 6,
          "jul": 7, "aug": 8, "sep": 9, "okt": 10, "nov": 11, "dec": 12}
NAMES = ["Oskarshamn 3", "Ringhals 3", "Ringhals 4", "Forsmark 1", "Forsmark 2", "Forsmark 3"]

with open("forecast.json") as f:
    fcj = json.load(f)
with open("explain_data.json") as f:
    ex = json.load(f)
today = dt.datetime.now(UTC).astimezone(SE).date()

wins = {}
for w in fcj.get("windows", []):
    wins.setdefault(w["day"], {})[w["kind"]] = w

def hh(iso):
    return dt.datetime.fromisoformat(iso).astimezone(SE).strftime("%H")

def describe(day):
    d = dt.date.fromisoformat(day)
    w = wins[day]
    a = w["snitt"]
    s = f"{WD[d.weekday()].capitalize()} {d:%d/%m}: snitt {a['avg_ore']:.0f} öre/kWh"
    if "billigast" in w:
        b = w["billigast"]
        s += f", lägst {b['avg_ore']:.0f} öre ({hh(b['start'])}–{hh(b['end'])})"
    if "dyrast" in w:
        c = w["dyrast"]
        s += f", högst {c['avg_ore']:.0f} öre ({hh(c['start'])}–{hh(c['end'])})"
    s += f" ({a['status']})."
    prev = wins.get((d - dt.timedelta(days=1)).isoformat(), {}).get("snitt")
    if prev and prev["avg_ore"]:
        p = (a["avg_ore"] - prev["avg_ore"]) / prev["avg_ore"] * 100
        if abs(p) >= 5:
            s += f" Snittet är {abs(p):.0f} % {'högre' if p > 0 else 'lägre'} än dagen innan."
    return s

def weather_sentences(day):
    prev = (dt.date.fromisoformat(day) - dt.timedelta(days=1)).isoformat()
    cand = []
    for name, label in REG.items():
        m = ex["weather"].get(name, {})
        if day in m and prev in m and m[prev] >= 2.0:
            p = (m[day] - m[prev]) / m[prev] * 100
            if abs(p) >= 25:
                cand.append((abs(p), f"vinden i {label} väntas bli {abs(p):.0f} % "
                             f"{'starkare' if p > 0 else 'svagare'} än dagen innan "
                             f"({m[prev]:.1f} → {m[day]:.1f} m/s)"))
    t = ex["weather"].get("temp_sthlm", {})
    if day in t and prev in t and abs(t[day] - t[prev]) >= 3:
        dd = t[day] - t[prev]
        cand.append((abs(dd) * 5, f"{abs(dd):.0f} grader {'varmare' if dd > 0 else 'kallare'} "
                     f"i Stockholm än dagen innan ({t[day]:.0f} °C)"))
    cand.sort(reverse=True)
    return [s for _, s in cand[:3]]

def model_sentence(day):
    e = ex["days"].get(day)
    if not e:
        return None
    items = sorted(((abs(v), g, v) for g, v in e["groups"].items() if abs(v) >= 2), reverse=True)[:3]
    s = f"Modellen utgår från normalnivån för timmarna (4-veckorssnitt): {e['base_ore']:.0f} öre."
    if items:
        s += " Modellens största justeringar: " + ", ".join(
            f"{g} {'höjer' if v > 0 else 'sänker'} {abs(v):.0f} öre" for _, g, v in items) + "."
    if abs(e["bias_ore"]) >= 3:
        s += (f" Prognosen {'höjs' if e['bias_ore'] > 0 else 'sänks'} dessutom "
              f"{abs(e['bias_ore']):.0f} öre för att korrigera för senaste veckornas fel.")
    return s

def nuclear_outages():
    try:
        req = urllib.request.Request("https://www.nordiskkarnkraft.se/sv/se",
                                     headers={"User-Agent": "HomeAssistant-privat/1.0"})
        raw = urllib.request.urlopen(req, timeout=30).read().decode("utf-8")
        raw = re.sub(r"<(script|style).*?</\1>", " ", raw, flags=re.S)
        text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
        text = re.sub(r"[\s\u00a0\u202f]+", " ", text)
        heads, seen = [], set()
        for m in re.finditer(r"(" + "|".join(NAMES) + r") [^,]{2,30}, [^,]{2,30} län", text):
            if m.group(1) not in seen:
                seen.add(m.group(1))
                heads.append((m.start(), m.group(1)))
        res = []
        for i, (pos, name) in enumerate(heads):
            end = heads[i + 1][0] if i + 1 < len(heads) else pos + 3000
            blk = text[pos:end]
            st = re.search(r"län\s+(.+?)\s+(?:\d+\s*%\s*)?Nuvarande effekt", blk)
            ex_ = re.search(r"Förväntat färdigställande\s+(\d{1,2})\s+([a-zåäö]+)\.?\s+(\d{4})", blk)
            if st and ex_ and st.group(1).strip().lower() != "i drift":
                mon = MONTHS.get(ex_.group(2)[:3])
                if mon:
                    back = dt.date(int(ex_.group(3)), mon, int(ex_.group(1)))
                    if back >= today:
                        res.append((name, back))
        return res
    except Exception as e:
        print("Kärnkraftssidan kunde inte tolkas:", type(e).__name__, flush=True)
        return []

def nuclear_sentences(day, outs):
    d = dt.date.fromisoformat(day)
    back = [f"{n} väntas tillbaka i drift {b:%d/%m}" for n, b in outs if b == d]
    still = [f"{n} (till {b:%d/%m})" for n, b in outs if d < b]
    s = []
    if back:
        s.append("; ".join(back) + ".")
    if still:
        s.append("Reaktorer i underhåll eller på begränsad effekt enligt plan: " + ", ".join(still) + ".")
    return s

outs = nuclear_outages()
texts = {}
for day in sorted(wins):
    if "snitt" not in wins[day] or dt.date.fromisoformat(day) < today:
        continue
    lines = [describe(day)]
    ws = weather_sentences(day)
    if ws:
        lines.append("Väder mot dagen innan: " + "; ".join(ws) + ".")
    ms = model_sentence(day) if wins[day]["snitt"]["status"] != "Nord Pool" else None
    if ms:
        lines.append(ms)
    lines += nuclear_sentences(day, outs)
    lines.append("Obs: planerade kärnkraftsstopp används inte som indata i modellen.")
    texts[day] = "\n".join(lines)

def esc(s):
    return (s.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n"))

def fold(line):
    out, cur, size = [], "", 0
    for ch in line:
        b = len(ch.encode("utf-8"))
        if size + b > 73:
            out.append(cur)
            cur, size = " ", 1
        cur += ch
        size += b
    out.append(cur)
    return out

with open("prisprognos.ics", encoding="utf-8", newline="") as f:
    src = f.read().split("\r\n")
res, cur = [], None
for ln in src:
    if ln.startswith("UID:snitt-"):
        cur = ln[10:20]
    if ln == "END:VEVENT":
        if cur in texts:
            res += fold("DESCRIPTION:" + esc(texts[cur]))
        cur = None
    res.append(ln)
with open("prisprognos.ics", "w", encoding="utf-8", newline="") as f:
    f.write("\r\n".join(res))
with open("explain.json", "w") as f:
    json.dump(texts, f, ensure_ascii=False, indent=1)
print("Förklaringar skrivna för", len(texts), "dagar,", len(outs), "reaktorer med planerad återgång")
