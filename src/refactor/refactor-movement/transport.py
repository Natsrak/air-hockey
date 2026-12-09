"""USB serial transport for the gantry JSON-lines protocol."""
import json
import time
from score_feed import ScoreFeed

LIMIT_RECOVERY_MODES = ('home_only', 'backoff_or_pause')


def send(port, packet):
    """Write one compact JSON line to the Pico."""
    data = (json.dumps(packet, separators=(',', ':'), allow_nan=False) + '\n').encode()
    if len(data) > 255:  # firmware line buffer limit
        raise ValueError('Command exceeds firmware input limit')
    if port.write(data) != len(data):  # partial write
        raise OSError('Incomplete serial write')
    port.flush()


class LimitSwitchRecovery(RuntimeError):
    """Firmware stopped the move and owns the bounded limit recovery."""


class CommandRejected(RuntimeError):
    """The Pico answered a command with status ERROR."""
    def __init__(self, response):
        """Keep the Pico's error reply for callers to inspect."""
        super().__init__(f'MCU error: {response}')
        self.response = response


class SerialGantry:
    """JSON-lines client for the gantry Pico over USB serial."""
    def __init__(
        self,
        port: str = "/dev/ttyACM0",
        baudrate: int = 115200,
    ):
        """Open the port, flush stale input and reset safety tracking."""
        import serial

        self.ser = serial.Serial(
            port=port,
            baudrate=baudrate,
            timeout=0.1,
            write_timeout=1.0,
        )

        # Some Arduino boards reset when serial opens.
        try:
            time.sleep(2)
            self.ser.reset_input_buffer()
        except BaseException:
            self.ser.close()
            raise
        self.next_id = 1
        self.safety_recovery_active = False
        self.limit_recovery_seen = False
        self.safety_verified = False
        self.last_safety_error = None
        self.safety_query_ids = False
        self.query_sequence = 1000000000
        self.score_feed = ScoreFeed()

    def ensure_motion_safety(self):
        """Check once via CONFIG that the firmware has limit-switch recovery before any MOVE."""
        if self.safety_verified:  # already checked on this connection
            return
        send(self.ser, {'cmd': 'CONFIG'})
        deadline=time.monotonic()+2
        # Wait up to 2 s for the CONFIG reply
        while time.monotonic()<deadline:
            try:
                response=json.loads(self.ser.readline().decode())
            except (ValueError,UnicodeDecodeError):
                continue
            self.observe_response(response)
            if not isinstance(response,dict) or response.get('status')!='CONFIG':  # not the CONFIG reply
                continue
            # Refuse motion on firmware without the limit interrupt and recovery
            if response.get('limit_interrupt') is not True or response.get('limit_recovery') not in LIMIT_RECOVERY_MODES:
                raise RuntimeError('Interrupt-based limit recovery firmware required; no MOVE sent')
            self.safety_verified=True
            return
        raise TimeoutError('Cannot verify motion safety firmware; no MOVE sent')

    def observe_response(self, response):
        """Track limit-recovery state and log safety events from any Pico message."""
        if not isinstance(response, dict):  # ignore non-object JSON
            return
        event=response.get('event')
        if response.get('status')=='CONFIG':  # revision 2+ echoes query ids
            self.safety_query_ids=response.get('limit_safety_revision',0)>=2
        if response.get('status')=='ERROR' or event=='limit_recovery_failed':  # remember the last error
            self.last_safety_error=dict(response)
        if response.get('type')=='safety' or response.get('reason')=='limit_switch':  # log switch trips
            print('PICO SAFETY '+json.dumps(response),flush=True)
        if event == 'unexpected_home_switch_cleared':  # log homing glitches
            print('PICO HOMING '+json.dumps(response), flush=True)
        # A trip or recovery start means the firmware owns motion
        if (response.get('reason') in ('limit_switch', 'limit_recovery_active')
                or event in ('limit_recovery_started', 'limit_recovery_settling')):
            self.safety_recovery_active = True
            self.limit_recovery_seen = True
        # STATE: homing or a pressed switch sets recovery; idle and homed clears it
        if response.get('type') == 'state':
            if response.get('homing') is True or response.get('limits', 0):
                self.safety_recovery_active = True
            elif (response.get('homing') is False and response.get('moving') is False
                  and response.get('homed') is True and response.get('position_source') == 'switch_homing'
                  and not response.get('recovery_failed')
                  and response.get('limit_recovery_phase') not in ('settling', 'homing', 'manual_homing')):
                self.safety_recovery_active = False
        if response.get('event') in ('limit_recovery_complete', 'limit_recovery_failed'):  # recovery ended
            self.safety_recovery_active = False
            self.limit_recovery_seen = True

    def send_move(
        self,
        x_m: float,
        y_m: float,
        angle_rad: float,
    ) -> int:
        """Send a MOVE in meters (converted to mm) and return its command id."""
        self.ensure_motion_safety()
        if self.safety_recovery_active:  # firmware is recovering from a trip
            raise LimitSwitchRecovery('Limit recovery active: firmware is homing; no MOVE sent')
        command_id = self.next_id
        self.next_id += 1

        # Convert planner coordinates from meters to millimeters.
        x_mm = x_m * 1000
        y_mm = y_m * 1000

        message = {
            "id": command_id,
            "cmd": "MOVE",
            "x_mm": x_mm,
            "y_mm": y_mm,
            "angle_rad": float(angle_rad),
        }

        send(self.ser, message)

        return command_id

    def wait_for_status(
        self,
        command_id: int,
        expected_status: str,
        timeout: float = 5.0,
        on_message=None,
    ) -> dict:
        """Wait for the reply to command_id with the expected status; raise on ERROR."""
        deadline = time.monotonic() + timeout

        # Read lines until the matching reply or the deadline
        while time.monotonic() < deadline:
            line = self.ser.readline()

            if not line:  # read timed out
                continue

            try:
                response = json.loads(
                    line.decode("utf-8").strip()
                )
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue

            self.observe_response(response)
            if not isinstance(response,dict):  # ignore non-object JSON
                continue

            if response.get("id") != command_id:  # reply to another command
                continue

            if on_message is not None:  # let the caller see every reply
                on_message(response)
            status = response.get("status")

            # A switch trip is recovery, not a plain rejection
            if status == "ERROR":
                if response.get('reason') == 'limit_switch':
                    raise LimitSwitchRecovery('Limit switch interrupted motion; firmware owns recovery')
                raise CommandRejected(response)

            if status == expected_status:  # the status we were waiting for
                return response

        raise TimeoutError(
            f"Timed out waiting for {expected_status} "
            f"for command {command_id}"
        )

    def move_and_wait(
        self,
        x_m: float,
        y_m: float,
        angle_rad: float,
        timeout: float = 5.0,
    ) -> None:
        """Send a MOVE and wait for ACCEPTED, then DONE."""
        command_id = self.send_move(
            x_m=x_m,
            y_m=y_m,
            angle_rad=angle_rad,
        )

        self.wait_for_status(
            command_id, "ACCEPTED", timeout=timeout
        )
        self.wait_for_status(
            command_id, "DONE", timeout=timeout
        )

    def stop(self, force=False, confirm=False) -> None:
        """Send STOP; force overrides recovery, confirm waits for ACCEPTED."""
        # Error cleanup must not cancel firmware-owned limit recovery. An
        # intentional operator abort can always use stop(force=True).
        if self.safety_recovery_active and not force:
            return
        packet = {'cmd': 'STOP'}
        if not force:  # ask the firmware to keep any recovery running
            packet['preserve_limit_recovery'] = True
        if confirm:  # an id makes the Pico reply
            packet['id'] = self.next_id
            self.next_id += 1
        send(self.ser, packet)
        if confirm:  # block until the Pico acknowledges
            self.wait_for_status(packet['id'], 'ACCEPTED', self.query_timeout)

    def close(self) -> None:
        """Close the serial port."""
        self.ser.close()
