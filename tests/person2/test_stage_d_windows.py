import numpy as np
import pandas as pd

from aem.config import PROJECT_ROOT
from aem.dataset import day_bounds_utc


def test_reserved_windows_use_elapsed_hours_and_clamp_at_the_block_end(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "scripts/person2"))
    from benchmark_stage_d import ReservedScenario, outage_windows

    days = ("2017-03-25", "2017-03-26")
    outage = {"local_start": 20, "duration_hours": 7, "every_n_days": 1}
    windows, hour = outage_windows(days, outage, np.random.default_rng(0))
    first_start, first_end = map(pd.Timestamp, windows[0])
    _, last_end = map(pd.Timestamp, windows[-1])
    assert hour == 20
    assert first_end - first_start == pd.Timedelta(hours=7)
    assert first_end.tz_convert("Europe/Berlin").hour == 4
    assert last_end == day_bounds_utc(days[-1])[1]
    scenario = ReservedScenario("test", "test", "test", eligible_days=days, windows=windows)
    index = pd.date_range(day_bounds_utc(days[0])[0], last_end, freq="h", inclusive="left")
    mask = scenario._outage_fn()(index)
    assert not mask[0]
    assert mask.sum() == 11


def test_reserved_window_draw_is_reproducible_and_local_to_the_case(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "scripts/person2"))
    from benchmark_stage_d import outage_windows

    days = ("2017-10-28", "2017-10-29")
    outage = {"start_hour_choices": [15, 16, 17], "duration_hours": 5, "every_n_days": 1}
    a = outage_windows(days, outage, np.random.default_rng(811))
    b = outage_windows(days, outage, np.random.default_rng(811))
    assert a == b
    intervals, hour = a
    assert hour in outage["start_hour_choices"]
    assert all(pd.Timestamp(start).tz_convert("Europe/Berlin").hour == hour for start, end in intervals)
    assert outage_windows(days, None, np.random.default_rng(811)) == ((), None)


def test_season_labels_accept_the_episode_table_series(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "scripts/person2"))
    from summarize_stage_d import season_for

    blocks = pd.Series(["2016-12-01", "2017-03-01", "2017-06-01", "2017-09-01"])
    assert season_for(blocks).tolist() == ["DJF", "MAM", "JJA", "SON"]
