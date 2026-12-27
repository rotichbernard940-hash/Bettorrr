"""Football analysis MCP connector. Probabilities are estimates, never guarantees."""
import csv
import hashlib
import math
import os
import threading
import time
from html import escape
from zoneinfo import ZoneInfo
from datetime import datetime, timedelta, timezone

import httpx
from mcp.server.fastmcp import FastMCP
from starlette.responses import HTMLResponse

API = "https://api.football-data.org/v4"
LEAGUES = {"PL": "Premier League", "PD": "La Liga", "SA": "Serie A",
           "BL1": "Bundesliga", "FL1": "Ligue 1", "CL": "Champions League",
           "ELC": "Championship", "DED": "Eredivisie",
           "PPL": "Primeira Liga", "BSA": "Brazil Serie A"}
mcp = FastMCP("football-analyst", host="0.0.0.0",
              port=int(os.environ.get("PORT", 8000)))
_cache = {}
FD = "https://football-data.co.uk"
CSV_LEAGUES = {"E2": "League One", "E3": "League Two", "EC": "National League",
    "SC0": "Scottish Premiership", "SC1": "Scottish Championship",
    "SC2": "Scottish League One", "SC3": "Scottish League Two",
    "D2": "2. Bundesliga", "I2": "Serie B", "SP2": "La Liga 2",
    "F2": "Ligue 2", "B1": "Belgian Pro League", "T1": "Turkish Super Lig",
    "G1": "Greek Super League"}
LEAGUES.update(CSV_LEAGUES)


def read_csv(url):
    if url not in _cache or time.time() - _cache[url][0] > 900:
        r = httpx.get(url, timeout=30, follow_redirects=True)
        r.raise_for_status()
        text = r.content.decode("utf-8-sig", errors="replace")
        _cache[url] = (time.time(), list(csv.DictReader(text.splitlines())))
    return _cache[url][1]


def csv_matches(code):
    """Results and fixtures from football-data.co.uk, shaped like the API's."""
    now = datetime.now(timezone.utc)
    year = now.year % 100 - (now.month < 7)
    results = read_csv(f"{FD}/mmz4281/{year}{year + 1}/{code}.csv")
    fixtures = [r for r in read_csv(f"{FD}/fixtures.csv") if r.get("Div") == code]

    def match(r, status):
        when = datetime.strptime(
            f"{r['Date']} {r.get('Time') or '15:00'}", "%d/%m/%Y %H:%M"
        ).replace(tzinfo=ZoneInfo("Europe/London")).astimezone(timezone.utc)
        score = ({"home": int(r["FTHG"]), "away": int(r["FTAG"])}
                 if status == "FINISHED" else {})
        return {"status": status, "utcDate": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "homeTeam": {"name": r["HomeTeam"]},
                "awayTeam": {"name": r["AwayTeam"]},
                "score": {"fullTime": score}}

    done = [match(r, "FINISHED") for r in results if r.get("FTHG")]
    played = {(m["homeTeam"]["name"], m["awayTeam"]["name"]) for m in done}
    return done + [match(r, "SCHEDULED") for r in fixtures
                   if (r["HomeTeam"], r["AwayTeam"]) not in played]


def get_matches(league):
    """Season matches, cached 15 minutes to respect the free rate limit."""
    if league not in LEAGUES:
        raise ValueError(f"League must be one of {list(LEAGUES)}")
    if league in CSV_LEAGUES:
        return csv_matches(league)
    if league in _cache and time.time() - _cache[league][0] < 900:
        return _cache[league][1]
    r = httpx.get(f"{API}/competitions/{league}/matches", timeout=30,
                  headers={"X-Auth-Token": os.environ["FOOTBALL_API_KEY"]})
    r.raise_for_status()
    data = r.json()["matches"]
    _cache[league] = (time.time(), data)
    return data


def predict(matches, home, away):
    """Poisson model based on each team's home or away scoring record."""
    done = [m for m in matches if m["status"] == "FINISHED"]
    h = [m["score"]["fullTime"] for m in done if m["homeTeam"]["name"] == home]
    a = [m["score"]["fullTime"] for m in done if m["awayTeam"]["name"] == away]
    if len(h) < 4 or len(a) < 4:
        return None
    avg_h = sum(m["score"]["fullTime"]["home"] for m in done) / len(done)
    avg_a = sum(m["score"]["fullTime"]["away"] for m in done) / len(done)

    def rate(games, side, league_avg):
        # Blend in 4 average games so small samples don't look certain
        return (sum(g[side] for g in games) + 4 * league_avg) / (len(games) + 4)

    exp_h = rate(h, "home", avg_h) * rate(a, "home", avg_h) / avg_h
    exp_a = rate(a, "away", avg_a) * rate(h, "away", avg_a) / avg_a

    def pois(k, lam):
        return math.exp(-lam) * lam ** k / math.factorial(k)

    p = dict.fromkeys(["home_win", "draw", "away_win", "over_1_5",
                       "over_2_5", "both_score"], 0.0)
    total = 0.0
    for i in range(11):
        for j in range(11):
            x = pois(i, exp_h) * pois(j, exp_a)
            total += x
            p["home_win" if i > j else "draw" if i == j else "away_win"] += x
            p["over_1_5"] += x * (i + j > 1)
            p["over_2_5"] += x * (i + j > 2)
            p["both_score"] += x * (i > 0 and j > 0)
    p = {k: v / total for k, v in p.items()}
    p["under_2_5"] = 1 - p["over_2_5"]
    p["both_score_no"] = 1 - p["both_score"]
    p["home_or_draw"] = 1 - p["away_win"]
    p["away_or_draw"] = 1 - p["home_win"]
    p["home_or_away"] = 1 - p["draw"]
    return {k: round(100 * v, 1) for k, v in p.items()}


def upcoming(matches):
    games = [m for m in matches if m["status"] in ("SCHEDULED", "TIMED")
             and m["homeTeam"]["name"]]
    return sorted(games, key=lambda m: m["utcDate"])


@mcp.tool()
def analyse_league(league: str = "PL", limit: int = 10) -> list:
    """Probabilities (%) for upcoming matches. League: PL, PD, SA, BL1, FL1, CL."""
    matches = get_matches(league)
    return [{"date_utc": m["utcDate"], "home": m["homeTeam"]["name"],
             "away": m["awayTeam"]["name"],
             "probabilities": predict(matches, m["homeTeam"]["name"],
                                      m["awayTeam"]["name"])}
            for m in upcoming(matches)[:limit]]


@mcp.tool()
def top_picks(league: str = "PL", count: int = 3) -> dict:
    """Highest-probability picks among the next 10 matches. Not guaranteed."""
    picks = []
    for g in analyse_league(league, 10):
        if g["probabilities"]:
            market, pct = max(g["probabilities"].items(), key=lambda kv: kv[1])
            picks.append({"match": f"{g['home']} v {g['away']}",
                          "date_utc": g["date_utc"], "market": market,
                          "probability": pct,
                          "break_even_odds": round(100 / pct, 2)})
    picks.sort(key=lambda x: x["probability"], reverse=True)
    return {"picks": picks[:count],
            "warning": "Estimates only. Any pick can lose. The model ignores "
                       "injuries, line-ups and bookmaker odds."}


@mcp.tool()
def daily_picks(min_probability: float = 90, count: int = 7) -> dict:
    """Picks for all leagues in the next 24 hours. May return fewer than asked."""
    now = datetime.now(timezone.utc)
    start, end = (t.strftime("%Y-%m-%dT%H:%M:%SZ")
                  for t in (now, now + timedelta(hours=24)))
    picks, skipped = [], []
    for code, name in LEAGUES.items():
        try:
            matches = get_matches(code)
        except Exception:
            skipped.append(name)
            continue
        for m in upcoming(matches):
            if not start <= m["utcDate"] <= end:
                continue
            home, away = m["homeTeam"]["name"], m["awayTeam"]["name"]
            p = predict(matches, home, away)
            if not p:
                continue
            market, pct = max(p.items(), key=lambda kv: kv[1])
            if pct >= min_probability:
                picks.append({"league": name, "match": f"{home} v {away}",
                              "date_utc": m["utcDate"], "market": market,
                              "probability": pct,
                              "break_even_odds": round(100 / pct, 2)})
    picks.sort(key=lambda x: x["probability"], reverse=True)
    return {"picks": picks[:count], "leagues_not_loaded": skipped,
            "warning": "Estimates only. Any pick can lose."}


LABELS = {"home_win": "Home win", "draw": "Draw", "away_win": "Away win",
          "over_1_5": "Over 1.5 goals", "over_2_5": "Over 2.5 goals",
          "under_2_5": "Under 2.5 goals", "both_score": "GG",
          "both_score_no": "NG", "home_or_draw": "Double chance 1X",
          "away_or_draw": "Double chance X2", "home_or_away": "Double chance 12"}


def best_picks(count=4, minimum=80):
    """Today's picks (Kenya date), 80%+, listed in kick-off order."""
    now = datetime.now(timezone.utc)
    midnight = (now + timedelta(hours=3)).replace(
        hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    start, end = (t.strftime("%Y-%m-%dT%H:%M:%SZ")
                  for t in (now, midnight - timedelta(hours=3, seconds=1)))
    found, skipped = [], []
    for code, name in LEAGUES.items():
        try:
            matches = get_matches(code)
        except Exception:
            skipped.append(name)
            continue
        for m in upcoming(matches):
            if not start <= m["utcDate"] <= end:
                continue
            home, away = m["homeTeam"]["name"], m["awayTeam"]["name"]
            p = predict(matches, home, away)
            if p:
                market, pct = max(p.items(), key=lambda kv: kv[1])
                if pct >= minimum:
                    found.append((pct, m["utcDate"], name, home, away, market))
    best = sorted(found, reverse=True)[:count]
    return sorted(best, key=lambda x: x[1]), skipped


def slip_html(pool):
    """Up to 4 of today's 80%+ picks whose fair odds total at least 2."""
    legs = sorted(pool)[:4]
    chance = math.prod(x[0] / 100 for x in legs)
    head = "<h2>Accumulator &middot; HIGH RISK</h2>"
    if len(legs) < 2 or not 2 <= 1 / chance <= 4:
        return head + ("<p>No slip today: the 80%+ matches left can't reach "
                       "total odds of 2.</p>")
    items = "".join(f"<li>{escape(x[3])} v {escape(x[4])}: {LABELS[x[5]]}</li>"
                    for x in sorted(legs, key=lambda x: x[1]))
    return head + (f"<ul>{items}</ul><p>Fair total odds <b>{1 / chance:.2f}</b>"
                   f". Estimated chance all win: <b>{chance:.0%}</b>. "
                   "Bookmaker odds will differ.</p>")


def won(market, h, a):
    return {"home_win": h > a, "draw": h == a, "away_win": a > h,
            "over_1_5": h + a > 1, "over_2_5": h + a > 2,
            "under_2_5": h + a < 3, "both_score": h > 0 and a > 0,
            "both_score_no": h == 0 or a == 0, "home_or_draw": h >= a,
            "away_or_draw": a >= h, "home_or_away": h != a}[market]


def history(days=7):
    """Re-runs the model on past days, using only earlier results."""
    today = (datetime.now(timezone.utc) + timedelta(hours=3)).date()
    by_day = {}
    for code in LEAGUES:
        try:
            done = [m for m in get_matches(code) if m["status"] == "FINISHED"]
        except Exception:
            continue
        for m in done:
            utc = datetime.strptime(m["utcDate"], "%Y-%m-%dT%H:%M:%SZ")
            day = (utc + timedelta(hours=3)).date()
            if not 0 <= (today - day).days <= days:
                continue
            cut = f"{day - timedelta(days=1)}T21:00:00Z"
            home, away = m["homeTeam"]["name"], m["awayTeam"]["name"]
            p = predict([x for x in done if x["utcDate"] < cut], home, away)
            if not p:
                continue
            market, pct = max(p.items(), key=lambda kv: kv[1])
            if pct >= 80:
                sc = m["score"]["fullTime"]
                by_day.setdefault(day, []).append(
                    (pct, home, away, market, sc["home"], sc["away"]))
    return {d: sorted(v, reverse=True)[:4] for d, v in by_day.items()}


def table(head, rows):
    return ("<table><tr>" + "".join(f"<th>{h}</th>" for h in head)
            + "</tr>" + rows + "</table>")


CSS = """:root{--bg:#0b1220;--card:#131c2e;--text:#f1f5f9;--gold:#facc15}
.light{--bg:#f1f5f9;--card:#fff;--text:#0f172a;--gold:#a16207}
body{margin:0;font-family:system-ui,sans-serif;background:var(--bg);color:var(--text)}
header{display:flex;justify-content:space-between;align-items:center;
padding:14px 16px;background:#065f46;color:#fff}header b{font-size:24px}
button{border:0;border-radius:8px;padding:10px 12px;font-size:15px;
background:#16a34a;color:#fff;margin:2px}
main{max-width:640px;margin:auto;padding:12px}
.page{display:none}.page.on{display:block}
#menu{display:none;background:var(--card);padding:10px 16px}#menu.on{display:block}
table{width:100%;border-collapse:collapse;background:var(--card);margin:12px 0;
font-size:14px}th{background:#16a34a;color:#fff;text-align:left}
th,td{padding:10px 8px;border-bottom:1px solid #64748b55}
.record{background:var(--card);border-left:5px solid var(--gold);
padding:14px;border-radius:8px;font-size:18px}
.pct{color:var(--gold);font-weight:700}a{color:var(--gold)}"""

JS = """function show(id){document.querySelectorAll('.page').forEach(
e=>e.classList.toggle('on',e.id==id));
document.getElementById('menu').classList.remove('on')}
function theme(){var l=document.body.classList.toggle('light');
try{localStorage.setItem('light',l?'1':'')}catch(e){}}
try{if(localStorage.getItem('light'))document.body.classList.add('light')}catch(e){}"""

TERMS = """<h2>Terms of use</h2><ol>
<li>For adults aged 18 and over only.</li>
<li>Picks are computer estimates for information. No win is guaranteed.</li>
<li>Bettorrr does not take bets or hold money.</li>
<li>You decide whether to bet and you carry any loss.</li>
<li>Data may be late, incomplete or wrong.</li>
<li>The free service may change or stop at any time.</li></ol>"""


def free_picks(count=4):
    """Today's picks near 50%, shuffled by date so they stay put all day."""
    now = datetime.now(timezone.utc)
    today = (now + timedelta(hours=3)).date()
    start = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    end = f"{today}T20:59:59Z"
    found = []
    for code, name in LEAGUES.items():
        try:
            matches = get_matches(code)
        except Exception:
            continue
        for m in upcoming(matches):
            if not start <= m["utcDate"] <= end:
                continue
            home, away = m["homeTeam"]["name"], m["awayTeam"]["name"]
            p = predict(matches, home, away) or {}
            near = [(abs(v - 50), k, v) for k, v in p.items() if 45 <= v <= 55]
            if near:
                _, market, pct = min(near)
                key = hashlib.md5(f"{today}{home}{away}".encode()).hexdigest()
                found.append((key, m["utcDate"], name, home, away, market, pct))
    return sorted(sorted(found)[:count], key=lambda x: x[1])


def build_page():
    pool, skipped = best_picks(1000)
    past = history()
    rows = ""
    for pct, date, league, home, away, market in sorted(
            sorted(pool, reverse=True)[:4], key=lambda x: x[1]):
        when = datetime.strptime(date, "%Y-%m-%dT%H:%M:%SZ") + timedelta(hours=3)
        rows += (f"<tr><td>{when:%H:%M}</td><td>{escape(home)} v {escape(away)}"
                 f"<br><small>{league}</small></td><td>{LABELS[market]}<br>"
                 f"<span class=pct>{pct}%</span></td></tr>")
    today = (table(["Time", "Match", "Pick"], rows) if rows
             else "<p>No more matches today reach 80%.</p>") + slip_html(pool)
    if skipped:
        today += "<p><small>Could not load: " + ", ".join(skipped) + "</small></p>"
    rows = ""
    for _, date, league, home, away, market, pct in free_picks():
        when = datetime.strptime(date, "%Y-%m-%dT%H:%M:%SZ") + timedelta(hours=3)
        rows += (f"<tr><td>{when:%H:%M}</td><td>{escape(home)} v {escape(away)}"
                 f"<br><small>{league}</small></td><td>{LABELS[market]}<br>"
                 f"<span class=pct>{pct}%</span></td></tr>")
    free = (table(["Time", "Match", "Pick"], rows) if rows
            else "<p>No free tips left today.</p>")
    nav = ("<p class=record>&#11088; Premium: free for now, paid soon.</p>"
           "<button onclick=\"show('today')\">Today</button>"
           "<button onclick=\"show('tomorrow')\">Tomorrow</button>"
           "<button onclick=\"show('history')\">History</button>")
    old, hits, total = "", 0, 0
    for day in sorted(past, reverse=True):
        rows = ""
        for pct, home, away, market, h, a in past[day]:
            ok = won(market, h, a)
            hits, total = hits + ok, total + 1
            if ok:
                rows += (f"<tr><td>{escape(home)} v {escape(away)}</td>"
                         f"<td>{LABELS[market]}</td>"
                         f"<td class=pct>{h}-{a} &#9989;</td></tr>")
        if rows:
            old += f"<h3>{day:%d %b}</h3>" + table(
                ["Winning pick", "Market", "Score"], rows)
    summary = (f"<p class=record><b>{hits} won &middot; {total - hits} lost"
               f"</b><br>{hits / total:.0%} of {total} picks. Winners are "
               "listed below.</p>" if total else "<p>No past results yet.</p>")
    contact = ("<p>Contact: <a href='tel:0722899768'>0722 899 768</a></p>")
    return (
        "<!doctype html><meta charset=utf-8><title>Bettorrr</title>"
        "<meta name=viewport content='width=device-width,initial-scale=1'>"
        f"<style>{CSS}</style><header><b>&#9917; Bettorrr</b><button onclick="
        "\"document.getElementById('menu').classList.toggle('on')\">&#9776;"
        "</button></header><div id=menu><button onclick=\"show('terms')\">Terms"
        "</button><button onclick=\"show('settings')\">App settings</button>"
        f"{contact}</div><main><button onclick=\"show('free')\">Free tips</button>"
        "<button onclick=\"show('today')\">&#11088; Premium</button>"
        f"<section id=free class='page on'><h2>Free tips</h2>{free}</section>"
        f"<section id=today class=page>{nav}<h2>Today</h2>{today}</section>"
        f"<section id=tomorrow class=page>{nav}<h2>Tomorrow</h2>"
        "<p>Coming soon.</p></section>"
        f"<section id=history class=page>{nav}<h2>Last 7 days</h2>{summary}{old}"
        "<p><small>Model re-run on past matches, not previously published picks."
        "</small></p></section>"
        f"<section id=terms class=page>{TERMS}{contact}</section>"
        "<section id=settings class=page><h2>App settings</h2>"
        "<button onclick=theme()>Light / dark mode</button></section>"
        "<p><small>Data-driven football picks. No win is guaranteed. 18+ only. "
        f"Bet responsibly.</small></p></main><script>{JS}</script>")


_page = {"html": "<meta charset=utf-8><meta http-equiv=refresh content=15>"
                 "<body style='font-family:sans-serif'><h2>Bettorrr</h2>"
                 "<p>Loading today's picks&hellip;</p>"}


def refresh_page():
    """Rebuild the page every 15 minutes so visitors never wait for data."""
    while True:
        try:
            _page["html"] = build_page()
        except Exception as error:
            print("Page refresh failed:", repr(error))
        time.sleep(900)


@mcp.custom_route("/", methods=["GET"])
async def home_page(request):
    return HTMLResponse(_page["html"])


if __name__ == "__main__":
    threading.Thread(target=refresh_page, daemon=True).start()
    mcp.run(transport="streamable-http")
