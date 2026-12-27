"""Football analysis MCP connector. Probabilities are estimates, never guarantees."""
import math
import os
import time
from html import escape
from datetime import datetime, timedelta, timezone

import httpx
from mcp.server.fastmcp import FastMCP
from starlette.concurrency import run_in_threadpool
from starlette.responses import HTMLResponse

API = "https://api.football-data.org/v4"
LEAGUES = {"PL": "Premier League", "PD": "La Liga", "SA": "Serie A",
           "BL1": "Bundesliga", "FL1": "Ligue 1", "CL": "Champions League",
           "ELC": "Championship", "DED": "Eredivisie",
           "PPL": "Primeira Liga", "BSA": "Brazil Serie A"}
mcp = FastMCP("football-analyst", host="0.0.0.0",
              port=int(os.environ.get("PORT", 8000)))
_cache = {}


def get_matches(league):
    """Season matches, cached 15 minutes to respect the free rate limit."""
    if league not in LEAGUES:
        raise ValueError(f"League must be one of {list(LEAGUES)}")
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
        except httpx.HTTPError:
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


@mcp.custom_route("/", methods=["GET"])
async def home_page(request):
    data = await run_in_threadpool(daily_picks)
    cards = ""
    for p in data["picks"]:
        utc = datetime.strptime(p["date_utc"], "%Y-%m-%dT%H:%M:%SZ")
        when = (utc + timedelta(hours=3)).strftime("%d %b, %H:%M EAT")
        cards += (f"<article><small>{p['league']} · {when}</small>"
                  f"<h2>{escape(p['match'])}</h2><p><b>{LABELS[p['market']]}</b>"
                  f" · estimated {p['probability']}% · break-even odds "
                  f"{p['break_even_odds']}</p></article>")
    cards = cards or "<p>No match reaches 90% in the next 24 hours.</p>"
    if data["leagues_not_loaded"]:
        cards += ("<p>Could not load: "
                  + ", ".join(data["leagues_not_loaded"]) + "</p>")
    return HTMLResponse(
        "<!doctype html><meta charset=utf-8><title>Bettorrr</title>"
        "<meta name=viewport content='width=device-width,initial-scale=1'>"
        "<style>body{font-family:sans-serif;max-width:600px;margin:auto;"
        "padding:16px;background:#0d1117;color:#eee}article{background:#161b22;"
        "padding:12px;border-radius:10px;margin:12px 0}h2{font-size:18px}</style>"
        "<h1>Bettorrr daily picks</h1>" + cards +
        "<p><small>Model estimates, not guarantees. Any pick can lose. "
        "18+ only. Bet only what you can afford to lose.</small></p>")


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
