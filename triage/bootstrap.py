import json
import os
from pathlib import Path

from triage.adapters.classifiers import FixtureClassifier, LocalVllmClassifier
from triage.application import ScreenRequest
from triage.domain import Classification


CASES = Path(__file__).resolve().parent.parent / "fixtures" / "cases.json"


def load_cases() -> list[dict]:
    return json.loads(CASES.read_text())


def create_screen() -> ScreenRequest:
    backend = os.environ.get("TRIAGE_BACKEND", "fixture")
    if backend == "fixture":
        return ScreenRequest(
            FixtureClassifier(
                {
                    case["text"]: Classification(case["fixture_label"])
                    for case in load_cases()
                }
            )
        )
    if backend == "vllm":
        port = int(os.environ.get("TRIAGE_MODEL_PORT", "8108"))
        if not 1 <= port <= 65535:
            raise ValueError("Use a valid loopback model port.")
        return ScreenRequest(
            LocalVllmClassifier(port, os.environ.get("TRIAGE_MODEL", "triage-awq"))
        )
    raise ValueError("Use fixture or vllm for TRIAGE_BACKEND.")


def create_live_app():
    from triage.adapters.http import create_app

    return create_app(create_screen())
