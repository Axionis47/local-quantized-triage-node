from dataclasses import dataclass
from typing import Protocol

from triage.domain import (
    Classification,
    Decision,
    Route,
    recognizes_identifier,
    route_from,
)


class ClassifierUnavailable(Exception):
    """The local classifier returned no usable classification."""


class Classifier(Protocol):
    def classify(self, text: str) -> Classification: ...


@dataclass(frozen=True)
class ScreenRequest:
    classifier: Classifier

    def run(self, text: str) -> Decision:
        if not text.strip() or len(text) > 8000:
            return Decision(Route.HOLD, "invalid_input")
        if recognizes_identifier(text):
            return Decision(Route.HOLD, "recognized_identifier")
        try:
            return route_from(self.classifier.classify(text))
        except ClassifierUnavailable:
            return Decision(Route.HOLD, "classifier_unavailable")
