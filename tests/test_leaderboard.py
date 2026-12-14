import json

from nanoloop.cli import main
from nanoloop.report import ROOT, verdict, verify_submission

EX = f"{ROOT}/leaderboard/example_submission.json"


def test_example_submission_valid():
    assert verify_submission(EX) == []


def test_rejects_cherry_picked_and_missing_ood(tmp_path):
    sub = json.load(open(EX))
    sub["runs"][2]["seed"] = 7
    del sub["runs"][0]["metrics"]["ood"]
    sub["runs"][1]["train_flops"] = 1e18
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(sub))
    errs = " ".join(verify_submission(str(p)))
    assert "seeds 0, 1, 2" in errs and "missing eval splits" in errs and "exceeds tier" in errs


def test_cli_verify_ok(capsys):
    main(["verify-submission", EX])
    assert "OK" in capsys.readouterr().out


def test_win_rule():
    assert verdict([3.0, 3.5, 2.8], 2.5) == "WIN"
    assert verdict([6.0, 0.5, 2.0], 2.5) != "WIN"          # mean ok but not > 2 std
    assert verdict([3.0, -1.0, 7.0], 2.5) != "WIN"         # sign flip
    assert verdict([-3.0, -3.2, -2.9], 2.5) == "LOSS"
