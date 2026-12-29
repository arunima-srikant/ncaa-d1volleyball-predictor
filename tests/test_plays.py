import json

import pandas as pd

from vbpredict import pbp, plays
from vbpredict.plays import ACE, ATTACK_ERROR, BLOCK_POINT, KILL, OTHER_POINT, SERVE_ERROR

SIDE = {"Kentucky": 0, "Texas A&M": 1}


def idx_factory():
    players, lookup = [], {}

    def idx(name):
        name = (name or "").strip()
        if not name:
            return -1
        if name not in lookup:
            lookup[name] = len(players)
            players.append(name)
        return lookup[name]
    return players, idx


def touches(events, scorer):
    players, idx = idx_factory()
    return plays.rally_touches(events, SIDE, scorer, idx), players


def test_a_normal_rally_ends_with_a_kill_by_the_scoring_side():
    ev = [("Kentucky", "Serve", "Ann Lee"), ("Texas A&M", "Reception", "Bo Chu"), ("Texas A&M", "Set", "Cy Dunn"),
          ("Texas A&M", "Attack", "Di Eng"), ("Texas A&M", "Kill", "Di Eng")]
    got, players = touches(ev, 1)
    assert [t[:2] for t in got] == [[0, 0], [1, 1], [1, 2], [1, 3], [1, KILL]]
    assert players[got[-1][2]] == "Di Eng"


def test_on_an_error_the_listed_team_is_the_scorer_and_the_actor_is_the_other_side():
    ev = [("Kentucky", "Serve", "Ann Lee"), ("Texas A&M", "Reception", "Bo Chu"), ("Texas A&M", "Set", "Cy Dunn"),
          ("Texas A&M", "Attack", "Di Eng"), ("Kentucky", "Attack error", "Di Eng")]  # Kentucky scored; Texas A&M erred
    got, _ = touches(ev, 0)
    assert got[-1][:2] == [1, ATTACK_ERROR]
    got, _ = touches([("Kentucky", "Serve", "Ann Lee"), ("Texas A&M", "Service error", "Ann Lee")], 1)
    assert got[-1][:2] == [0, SERVE_ERROR]  # the server's own side made the error


def test_an_ace_and_a_block_point_and_a_missing_ending():
    got, _ = touches([("Kentucky", "Serve", "Ann Lee"), ("Kentucky", "Ace", "Ann Lee")], 0)
    assert got[-1][:2] == [0, ACE]
    blocks = [("Kentucky", "Serve", "A"), ("Texas A&M", "Reception", "B"), ("Texas A&M", "Attack", "C"),
              ("Kentucky", "Block", "D"), ("Kentucky", "Block", "E"), ("Kentucky", "Block", "D, E")]
    got, players = touches(blocks, 0)
    assert got[-1][:2] == [0, BLOCK_POINT] and players[got[-1][2]] == "D, E"  # three block rows are one block
    got, _ = touches([("Kentucky", "Serve", "A"), ("Texas A&M", "Reception", "B")], 1)
    assert got[-1][:2] == [1, OTHER_POINT]  # no recorded ending: close it with the real scorer


def test_timeouts_and_other_rows_are_ignored():
    ev = [("Kentucky", "Serve", "A"), ("Media timeout", "Media timeout", ""), ("Kentucky", "Ace", "A")]
    got, _ = touches(ev, 0)
    assert len(got) == 2


def test_events_come_out_with_each_rally():
    header = ["date", "contestid", "set", "away_team", "home_team", "score", "team", "event", "player", "description"]
    rows = [header,
            ["12/01/2025", "5", "1", "Away U", "Home U", "0-0", "Away U", "Serve", "S1", ""],
            ["12/01/2025", "5", "1", "Away U", "Home U", "0-0", "Home U", "Reception", "R1", ""],
            ["12/01/2025", "5", "1", "Away U", "Home U", "0-1", "Home U", "Kill", "R1", ""],
            ["12/01/2025", "9", "1", "X", "Y", "0-0", "X", "Serve", "Z", ""]]
    got = list(pbp.rallies_from_rows(rows, keep=lambda d, a, h: a == "Away U", with_events=True))
    assert len(got) == 1 and got[0][-1] == [("Away U", "Serve", "S1"), ("Home U", "Reception", "R1"), ("Home U", "Kill", "R1")]


def test_build_plays_matches_replays_and_skips_misaligned_matches():
    events = [("Kentucky", "Serve", "A"), ("Kentucky", "Ace", "A")]
    extract = pd.DataFrame([["1", "12/01/2025", 1, "Texas A&M", "Kentucky", 0, 0, 1, 1, json.dumps(events)]], columns=plays.EVENT_COLUMNS)
    good = {"id": "g", "season": "s", "date": "2025-12-01", "a": "Kentucky", "b": "Texas A&M", "rallies": {"a": [1], "a_won": [1]}}
    bad = {**good, "id": "b", "rallies": {"a": [1, 2], "a_won": [1, 0]}}  # the replay has more rallies than the events
    out = plays.build_plays(extract, [good, bad])
    assert list(out["s"]) == ["g"]
    assert out["s"]["g"]["rallies"] == [[[0, 0, 0], [0, ACE, 0]]] and out["s"]["g"]["players"] == ["A"]
