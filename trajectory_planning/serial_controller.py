# Vibe coded via chat
import json
import time

import serial

from trajectory_planning.units import m_to_mm


class LimitSwitchRecovery(RuntimeError):
    """Firmware stopped the move and owns the bounded home-only recovery."""


class SerialGantry:
    def __init__(
        self,
        port: str = "/dev/ttyACM0",
        baudrate: int = 115200,
    ):
        self.ser = serial.Serial(
            port=port,
            baudrate=baudrate,
            timeout=0.1,
            write_timeout=1.0,
        )

        # Some Arduino boards reset when serial opens.
        time.sleep(2)
        self.ser.reset_input_buffer()
        self.next_id = 1
        self.safety_recovery_active = False
        self.safety_verified = False
        self.last_safety_error = None
        self.safety_query_ids = False
        self.query_sequence = 1000000000

    def ensure_motion_safety(self):
        if self.safety_verified:
            return
        self.ser.write(b'{"cmd":"CONFIG"}\n')
        self.ser.flush()
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            try:
                response=json.loads(self.ser.readline().decode())
            except (ValueError,UnicodeDecodeError):
                continue
            self.observe_response(response)
            if not isinstance(response,dict) or response.get('status')!='CONFIG':
                continue
            if response.get('limit_interrupt') is not True or response.get('limit_recovery')!='home_only':
                raise RuntimeError('Interrupt/home-only safety firmware required; no MOVE sent')
            self.safety_verified=True
            return
        raise TimeoutError('Cannot verify motion safety firmware; no MOVE sent')

    def observe_response(self, response):
        if not isinstance(response, dict):
            return
        event=response.get('event')
        if response.get('status')=='CONFIG':
            self.safety_query_ids=response.get('limit_safety_revision',0)>=2
        if response.get('status')=='ERROR' or event=='limit_recovery_failed':
            self.last_safety_error=dict(response)
        if response.get('type')=='safety' or response.get('reason')=='limit_switch':
            print('PICO SAFETY '+json.dumps(response),flush=True)
        if response.get('reason') == 'limit_switch' or event in ('limit_recovery_started','limit_recovery_settling'):
            self.safety_recovery_active = True
        if response.get('type') == 'state' and (response.get('homing') is True or response.get('limits', 0)):
            self.safety_recovery_active = True
        if response.get('event') in ('limit_recovery_complete', 'limit_recovery_failed'):
            self.safety_recovery_active = False

    def send_move(
        self,
        x_m: float,
        y_m: float,
        angle_rad: float,
    ) -> int:
        self.ensure_motion_safety()
        if self.safety_recovery_active:
            raise LimitSwitchRecovery('Limit recovery active: firmware is homing; no MOVE sent')
        command_id = self.next_id
        self.next_id += 1

        # Convert planner coordinates from meters to millimeters.
        x_mm = m_to_mm(x_m)
        y_mm = m_to_mm(y_m)

        message = {
            "id": command_id,
            "cmd": "MOVE",
            "x_mm": x_mm,
            "y_mm": y_mm,
            "angle_rad": float(angle_rad),
        }

        payload = json.dumps(message) + "\n"
        self.ser.write(payload.encode("utf-8"))
        self.ser.flush()

        return command_id

    def wait_for_status(
        self,
        command_id: int,
        expected_status: str,
        timeout: float = 5.0,
    ) -> dict:
        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:
            line = self.ser.readline()

            if not line:
                continue

            try:
                response = json.loads(
                    line.decode("utf-8").strip()
                )
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue

            self.observe_response(response)
            if not isinstance(response,dict):
                continue

            if response.get("id") != command_id:
                continue

            status = response.get("status")

            if status == "ERROR":
                if response.get('reason') == 'limit_switch':
                    raise LimitSwitchRecovery('Limit switch interrupted motion; firmware is homing only')
                raise RuntimeError(
                    f"MCU error: "
                    f"{response.get('reason', 'unknown')}"
                )

            if status == expected_status:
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

    def stop(self, force=False) -> None:
        # Error cleanup must not cancel firmware-owned limit recovery. An
        # intentional operator abort can always use stop(force=True).
        if self.safety_recovery_active and not force:
            return
        message = {"cmd": "STOP"}
        self.ser.write(
            (json.dumps(message) + "\n").encode("utf-8")
        )
        self.ser.flush()

    def close(self) -> None:
        self.ser.close()
