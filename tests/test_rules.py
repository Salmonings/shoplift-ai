from shoplift.rules import (L_HIP, L_SHOULDER, L_WRIST, R_HIP, R_SHOULDER, R_WRIST,
                            RuleConfig, RuleEngine, Zone, point_in_polygon)

HV = Zone("cosmetics", "high_value", [(0, 0), (1000, 0), (1000, 1000), (0, 1000)])
BOX = (400, 200, 600, 800)  # feet at (500, 800), inside HV


def pose(wrist_l, wrist_r=(560, 420)):
    """Upright person: shoulders y=300, hips y=500 -> torso length 200."""
    k = [(500.0, 250.0)] * 17
    k[L_SHOULDER], k[R_SHOULDER] = (450, 300), (550, 300)
    k[L_HIP], k[R_HIP] = (460, 500), (540, 500)
    k[L_WRIST], k[R_WRIST] = wrist_l, wrist_r
    return k, [0.9] * 17


REACH = (250, 250)    # arm out to the shelf
POCKET = (465, 510)   # hand at the left hip
NEUTRAL = (400, 420)  # hand hanging, not at pocket


def run(engine, seq, t0=0.0, dt=0.25, tid=1):
    alerts = []
    for i, wl in enumerate(seq):
        k, c = pose(wl)
        alerts += engine.update(tid, BOX, k, c, t0 + i * dt)
    return alerts


def test_point_in_polygon():
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), sq)
    assert not point_in_polygon((15, 5), sq)


def test_two_reach_to_pocket_moves_alert():
    e = RuleEngine("cam", [HV], RuleConfig(concealment_min_events=2))
    alerts = run(e, [REACH, POCKET, NEUTRAL, REACH, POCKET])
    assert [a.rule for a in alerts] == ["concealment"]
    assert alerts[0].severity == "high"


def test_single_move_does_not_alert():
    e = RuleEngine("cam", [HV], RuleConfig(concealment_min_events=2))
    assert run(e, [REACH, POCKET, NEUTRAL, NEUTRAL]) == []


def test_slow_reach_to_pocket_ignored():
    e = RuleEngine("cam", [HV], RuleConfig(concealment_min_events=1, reach_to_conceal_seconds=1.0))
    seq = [REACH] + [NEUTRAL] * 8 + [POCKET]  # 2.25 s gap
    assert run(e, seq) == []


def test_outside_high_value_zone_ignored():
    floor = Zone("aisle", "floor", HV.polygon)
    e = RuleEngine("cam", [floor], RuleConfig(concealment_min_events=1))
    assert run(e, [REACH, POCKET, REACH, POCKET]) == []


def test_cooldown_blocks_repeat_alerts():
    e = RuleEngine("cam", [HV], RuleConfig(concealment_min_events=1, alert_cooldown_seconds=120))
    alerts = run(e, [REACH, POCKET, NEUTRAL, REACH, POCKET])
    assert len(alerts) == 1


def test_long_dwell():
    e = RuleEngine("cam", [HV], RuleConfig(dwell_seconds=30))
    alerts = run(e, [NEUTRAL] * 130, dt=0.25)  # 32 s
    assert [a.rule for a in alerts] == ["long_dwell"]


def test_exit_without_till():
    floor = Zone("floor", "floor", [(0, 0), (1000, 0), (1000, 600), (0, 600)])
    till = Zone("till1", "till", [(0, 600), (300, 600), (300, 1000), (0, 1000)])
    exit_ = Zone("door", "exit", [(700, 600), (1000, 600), (1000, 1000), (700, 1000)])
    e = RuleEngine("cam", [floor, till, exit_])
    k, c = pose(NEUTRAL)
    assert e.update(1, (400, 0, 600, 500), k, c, 0) == []           # on floor
    out = e.update(1, (750, 300, 950, 900), k, c, 1)                 # at exit
    assert [a.rule for a in out] == ["exit_without_till"]
    # a shopper who paid does not alert
    assert e.update(2, (400, 0, 600, 500), k, c, 0) == []
    assert e.update(2, (50, 300, 250, 800), k, c, 1) == []           # till
    assert e.update(2, (750, 300, 950, 900), k, c, 2) == []          # exit


def test_low_confidence_pose_ignored():
    e = RuleEngine("cam", [HV], RuleConfig(concealment_min_events=1))
    k, _ = pose(REACH)
    low = [0.1] * 17
    assert e.update(1, BOX, k, low, 0) == []
    k, _ = pose(POCKET)
    assert e.update(1, BOX, k, low, 0.25) == []


def test_cleanup_drops_stale_tracks():
    e = RuleEngine("cam", [HV], RuleConfig(track_timeout_seconds=5))
    run(e, [NEUTRAL])
    e.cleanup(100)
    assert e.tracks == {}


def test_describe_for_live_view():
    e = RuleEngine("cam", [HV], RuleConfig(concealment_min_events=2))
    run(e, [REACH])
    lines, level = e.describe(1, 0.0)
    assert lines[0] == "#1" and "cosmetics 0s" in lines and "L: reaching" in lines
    assert level == "watch"                                  # reach pending
    run(e, [POCKET, NEUTRAL], t0=0.25)
    lines, level = e.describe(1, 0.5)
    assert "conceal 1/2" in lines and level == "watch"
    run(e, [REACH, POCKET], t0=0.75)                         # second move fires the alert
    assert e.describe(1, 1.0)[1] == "alert"
    assert e.describe(1, 10.0)[1] == "ok"
    assert e.describe(99, 0.0) == (["#99"], "ok")            # unknown track


def test_describe_explains_why_nothing_fires():
    e = RuleEngine("cam", [HV], RuleConfig())
    k, c = pose(NEUTRAL)
    c[L_SHOULDER] = 0.1                                      # shoulder hidden
    e.update(1, BOX, k, c, 0.0)
    assert "pose unclear" in e.describe(1, 0.0)[0]
    e.update(2, (2000, 0, 2100, 300), k, [0.9] * 17, 0.0)    # feet outside every zone
    assert "no zone" in e.describe(2, 0.0)[0]
