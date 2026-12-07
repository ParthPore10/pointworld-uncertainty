"""Persistent communication with the Isaac simulator."""

import os
import json
import queue
import threading
import subprocess

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

ISAAC_HOME = Path.home() / "isaac"

ISAAC_PYTHON = ISAAC_HOME / "python.bat"

ISAAC_SCRIPT = ROOT / "isaac_integration/isaac_live.py"


class IsaacSimulatorClient:

    def __init__(self):

        if not ISAAC_PYTHON.exists():
            raise FileNotFoundError(ISAAC_PYTHON)

        if not ISAAC_SCRIPT.exists():
            raise FileNotFoundError(ISAAC_SCRIPT)

        environment = os.environ.copy()

        environment["PYTHONUNBUFFERED"] = "1"

        command = (
            f'cmd.exe /d /s /c '
            f'""{ISAAC_PYTHON}" "{ISAAC_SCRIPT}""'
        )

        self.messages = queue.Queue()

        print("\nSTARTING ISAAC SIMULATOR")

        self.process = subprocess.Popen(
            command,
            cwd=str(ISAAC_HOME),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=environment
        )

        self.reader = threading.Thread(
            target=self.read_output,
            daemon=True
        )

        self.reader.start()

        try:

            response = self.receive(timeout=300)

            if response["status"] != "ready":
                raise RuntimeError(response)

        except Exception:

            self.close()
            raise

        print("\nISAAC SIMULATOR READY")


    def read_output(self):

        try:

            for line in self.process.stdout:

                line = line.strip()

                if "PW_JSON:" not in line:
                    continue

                payload = line.split(
                    "PW_JSON:", 1
                )[1]

                try:

                    message = json.loads(payload)

                    self.messages.put(message)

                except json.JSONDecodeError:

                    print("Invalid simulator response:", line)

        finally:

            self.messages.put(None)


    def receive(self, timeout=120):

        try:

            response = self.messages.get(
                timeout=timeout
            )

        except queue.Empty:

            raise TimeoutError(
                "Isaac simulator response timed out."
            )

        if response is None:

            raise RuntimeError(
                "Isaac simulator terminated."
            )

        if response["status"] == "error":

            raise RuntimeError(
                response.get("message", "Unknown error")
            )

        return response


    def request(self, operation, **kwargs):

        if self.process.poll() is not None:

            raise RuntimeError(
                "Isaac simulator is not running."
            )

        message = {
            "operation": operation,
            **kwargs
        }

        self.process.stdin.write(
            json.dumps(message) + "\n"
        )

        self.process.stdin.flush()

        return self.receive()


    def observe(self, path):

        path = Path(path).resolve()

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        response = self.request(
            "observe",
            path=str(path)
        )

        with np.load(
            path,
            allow_pickle=False
        ) as data:

            sample = {
                key: data[key].copy()
                for key in data.files
            }

        object_points = sample.pop(
            "observed_object_points"
        )

        for key in ("__key__", "__domain__"):

            sample[key] = str(
                sample[key].item()
            )

        return sample, object_points, response


    def initialize_grasp(self, position):

        position = np.asarray(
            position,
            dtype=np.float64
        ).reshape(3)

        return self.request(
            "initialize_grasp",
            position=position.tolist()
        )


    def grasp_step(self):

        return self.request(
            "grasp_step"
        )


    def execute(self, action, action_scale=0.5):

        return self.request(
            "execute",
            action=action,
            action_scale=float(action_scale)
        )


    def close(self):

        if self.process.poll() is not None:
            return

        try:

            self.request("close")

            self.process.wait(timeout=30)

        except Exception:

            subprocess.run(
                [
                    "taskkill",
                    "/PID",
                    str(self.process.pid),
                    "/T",
                    "/F"
                ],
                capture_output=True
            )

        print("\nISAAC SIMULATOR CLOSED")