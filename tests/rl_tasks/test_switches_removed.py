"""Removed switches (dexengine.rl.tasks.switches_removed): physx_lite. A removed switch dies wherever it is given on —
`--set`, `--to-set`, an environment name in a launch or trainer environment, a record that holds it on or gives it —
and a record that holds it off without giving it (every file written while it existed) loads without it, with a
marker. The drawing processes use the training PhysX values: no reader of the old name is left in the task package."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dexengine.rl.tasks import env_flags
from dexengine.rl.tasks import switches as S
from dexengine.rl.tasks import switches_removed as SR

TRUNK = Path(__file__).parent / "data" / "switches_trunk_20261118.json"


def test_physx_lite_is_removed_and_not_a_switch():
    assert SR.REMOVED["physx_lite"][0] == "DEXENGINE_PHYSX_LITE"
    assert "physx_lite" not in S.FIELDS and "DEXENGINE_PHYSX_LITE" not in S.FIELD_OF
    with pytest.raises(KeyError, match="neither a switch"):
        env_flags.get("DEXENGINE_PHYSX_LITE")


def test_a_record_written_while_it_existed_loads_without_it(capsys):
    assert json.loads(TRUNK.read_text(encoding="utf-8"))["values"]["physx_lite"] is False
    sw, given = S.read(TRUNK)
    assert "physx_lite" not in given and not hasattr(sw, "physx_lite")
    assert "dropped physx_lite=False (removed switch" in capsys.readouterr().out


@pytest.mark.parametrize("held, given", [(True, False), (True, True), (False, True)])
def test_a_record_that_holds_it_on_or_gives_it_dies(held, given, tmp_path):
    body = json.loads(TRUNK.read_text(encoding="utf-8"))
    body["values"]["physx_lite"] = held
    body["given"] = [*body["given"], "physx_lite"] if given else [g for g in body["given"] if g != "physx_lite"]
    p = tmp_path / "s.json"
    p.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(S.SwitchError, match="removed switch physx_lite"):
        S.read(p)


@pytest.mark.parametrize("value", ["1", "true", "2"])
def test_its_environment_name_given_on_dies(value, tmp_path):
    with pytest.raises(S.SwitchError, match="removed switch physx_lite"):
        S.from_env_names({"DEXENGINE_PHYSX_LITE": value})
    with pytest.raises(SystemExit, match="removed switch physx_lite"):
        S.require_file({"DEXENGINE_PHYSX_LITE": value, S.SWITCHES_ENV: str(tmp_path / "none.json")})
    assert S.main(["--to-set", f"DEXENGINE_PHYSX_LITE={value}"]) == 2


@pytest.mark.parametrize("value", ["", "0"])
def test_off_is_the_behaviour_that_stays(value):
    sw, given = S.from_env_names({"DEXENGINE_PHYSX_LITE": value, "DEXENGINE_KEY_LIGHT": "3200"})
    assert given == {"key_light"} and sw == S.build({"key_light": "3200"})
    assert SR.env_error({"DEXENGINE_PHYSX_LITE": value}) == ""


def test_set_dies_with_the_reason(tmp_path):
    with pytest.raises(S.SwitchError, match="drawing uses the training PhysX values"):
        S.build({"physx_lite": "0"})
    assert S.main(["--write", str(tmp_path / "m.json"), "--set", "physx_lite=1"]) == 2
