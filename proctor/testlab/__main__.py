"""Run with: python -m proctor.testlab"""

from __future__ import annotations

import argparse
from pathlib import Path

from proctor.perception.face_landmarker import FaceLandmarkerError
from proctor.testlab.perception import LabPerception
from proctor.testlab.server import Lab, create_server


def main() -> None:
    parser = argparse.ArgumentParser(description="P&M Test Lab")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[2] / "evaluation_data" / "testlab")
    args = parser.parse_args()
    try:
        perception = LabPerception()
    except FaceLandmarkerError as exc:
        raise SystemExit(str(exc)) from exc
    args.data_dir.mkdir(parents=True, exist_ok=True)
    server = create_server(Lab(perception, args.data_dir), args.port)
    print(f"P&M Test Lab: http://localhost:{args.port}  (press Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        perception.close()


if __name__ == "__main__":
    main()
