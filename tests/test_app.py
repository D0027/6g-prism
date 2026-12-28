import json
from pathlib import Path

import torch

from prism import engine as E

ROOT = Path(__file__).parents[1]


def test_learned_optimiser_matches_kaggle():
    """Fresh users on CPU, so only statistically equal to the Kaggle test set."""
    m = E.LearnedOpt()
    m.load_state_dict(torch.load(ROOT / "models" / "learned_opt.pt", map_location="cpu", weights_only=True))
    ch = E.users(400, 999)
    with torch.no_grad():
        got = E.rate(ch, m.eval()(ch)).mean().item()
    want = next(r["sum_rate"] for r in json.loads((ROOT / "data" / "results.json").read_text())["test"] if r["method"] == "learned optimiser (10 steps)")
    print("sum rate here", round(got, 3), "Kaggle", want)
    assert abs(got - want) < 0.25


def test_app_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=200).run()
    assert not at.exception
    at.number_input[0].set_value(42).run()
    assert not at.exception
