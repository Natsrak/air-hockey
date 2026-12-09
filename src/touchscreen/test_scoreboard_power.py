import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from touchscreen import scoreboard_power


@pytest.mark.parametrize("protocol, response", [
    ("button-test", b"Pico released POWER\r\n"),
    ("gantry", b'{"id":1,"status":"DONE"}\n'),
    ("gantry", b'{"id":1,"status":"ERROR","reason":"unknown_cmd"}\n'),
    ("gantry", b""),
])
def test_startup_sends_one_pulse_attempt_and_closes_serial(monkeypatch, protocol, response):
    port = MagicMock()
    port.__enter__.return_value = port
    port.write.side_effect = len
    port.readline.return_value = response
    monkeypatch.setitem(sys.modules, "serial", SimpleNamespace(Serial=lambda *a, **kw: port))
    clock = iter((0, 0, 3))
    monkeypatch.setattr(scoreboard_power, "time", SimpleNamespace(
        sleep=lambda _: None, monotonic=lambda: next(clock)))

    scoreboard_power.pulse_scoreboard("/dev/test", protocol)

    port.write.assert_called_once()
    command = port.write.call_args.args[0]
    if protocol == "button-test":
        assert command == b"p\n"
    else:
        assert json.loads(command) == {"cmd": "SCOREBOARD_POWER", "id": 1}
    port.__exit__.assert_called_once()
