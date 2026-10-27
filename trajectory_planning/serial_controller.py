# Vibe coded with Chat
import json
import time

import serial

# Convert M -> mm for serial communication
METERS_TO_MM = 1000.0


class SerialGantry:
    def __init__(
        self,
        port="/dev/ttyACM0",
        baudrate=115200,
    ):
        self.ser = serial.Serial(
            port=port,
            baudrate=baudrate,
            timeout=0.1,
            write_timeout=1.0,
        )
        time.sleep(2)
        self.ser.reset_input_buffer()
        self.next_id = 1

    def send_move(self, x, y, angle_rad):
        command_id = self.next_id
        self.next_id += 1

        # Planner uses meters; MCU expects millimeters.
        x_mm = float(x) * METERS_TO_MM
        y_mm = float(y) * METERS_TO_MM

        message = {
            "id": command_id,
            "cmd": "MOVE",
            "x": x_mm,
            "y": y_mm,
            "angle": float(angle_rad),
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
                response = json.loads(line.decode("utf-8").strip())
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue

            if response.get("id") != command_id:
                continue

            status = response.get("status")

            if status == "ERROR":
                raise RuntimeError(
                    f"MCU error: {response.get('reason', 'unknown')}"
                )

            if status == expected_status:
                return response

        raise TimeoutError(
            f"Timed out waiting for {expected_status} "
            f"for command {command_id}"
        )

    def move_and_wait(
        self,
        x: float,
        y: float,
        angle_rad: float,
        timeout: float = 5.0,
    ) -> None:
        command_id = self.send_move(x, y, angle_rad)

        self.wait_for_status(
            command_id, "ACCEPTED", timeout=timeout
        )
        self.wait_for_status(
            command_id, "DONE", timeout=timeout
        )

    def stop(self) -> None:
        message = {"cmd": "STOP"}
        payload = json.dumps(message) + "\n"
        self.ser.write(payload.encode("utf-8"))
        self.ser.flush()

    def close(self) -> None:
        self.ser.close()
