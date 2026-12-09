"""Send a single external scoreboard power pulse on picker startup."""

import json
import sys
import time


def pulse_scoreboard(device, protocol):
    """Pulse scoreboard power once and wait up to 2 s for the Pico's confirmation."""
    import serial

    command_id = 1
    command = (b"p\n" if protocol == "button-test"
               else (json.dumps({"cmd": "SCOREBOARD_POWER", "id": command_id}) + "\n").encode("ascii"))
    try:
        with serial.Serial(device, 115200, timeout=0.1, write_timeout=1,
                           exclusive=True) as port:
            # The button-test sketch can wait up to three seconds for USB serial.
            time.sleep(3)
            port.reset_input_buffer()
            if port.write(command) != len(command):  # partial write: fail loudly
                raise OSError("Incomplete scoreboard command")
            deadline = time.monotonic() + 2
            # Read replies until confirmed or the 2 s deadline passes.
            while time.monotonic() < deadline:
                line = port.readline().strip()
                # Button-test sketch replies in plain text; the main sketch in JSON.
                if protocol == "button-test":
                    if line == b"Pico released POWER":  # power button released: done
                        return
                else:
                    try:
                        reply = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        continue
                    # Only the reply to our command counts; DONE or reject.
                    if isinstance(reply, dict) and reply.get("id") == command_id:
                        if reply.get("status") == "DONE":
                            return
                        raise ValueError(f"Scoreboard command rejected: {reply}")
            raise TimeoutError("No scoreboard power confirmation")
    except (OSError, ValueError) as error:
        print(f"Scoreboard startup: {error}", file=sys.stderr, flush=True)
