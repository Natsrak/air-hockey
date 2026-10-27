# Vibe coded via chat
import json
import time

import serial

from trajectory_planning.units import m_to_mm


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

    def send_move(
        self,
        x_m: float,
        y_m: float,
        angle_rad: float,
    ) -> int:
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

            if response.get("id") != command_id:
                continue

            status = response.get("status")

            if status == "ERROR":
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

    def stop(self) -> None:
        message = {"cmd": "STOP"}
        self.ser.write(
            (json.dumps(message) + "\n").encode("utf-8")
        )
        self.ser.flush()

    def close(self) -> None:
        self.ser.close()
