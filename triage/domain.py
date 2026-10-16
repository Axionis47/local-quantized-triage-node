from dataclasses import dataclass
from enum import StrEnum
import re


class Classification(StrEnum):
    CLEAR = "clear"
    SENSITIVE = "sensitive"
    UNCERTAIN = "uncertain"


class Route(StrEnum):
    ELIGIBLE = "eligible"
    HOLD = "hold"


@dataclass(frozen=True)
class Decision:
    route: Route
    reason: str


SSN = re.compile(r"(?<![0-9])[0-9]{3}-[0-9]{2}-[0-9]{4}(?![0-9])")
CARD = re.compile(r"(?<![0-9])(?:[0-9][ -]?){12,18}[0-9](?![0-9])")


def recognizes_identifier(text: str) -> bool:
    if SSN.search(text):
        return True
    for match in CARD.finditer(text):
        digits = match.group().replace(" ", "").replace("-", "")
        checksum = 0
        for offset, value in enumerate(reversed(digits)):
            digit = int(value) * (2 if offset % 2 else 1)
            checksum += digit - 9 if digit > 9 else digit
        if len(set(digits)) > 1 and checksum % 10 == 0:
            return True
    return False


def route_from(classification: Classification) -> Decision:
    if classification is Classification.CLEAR:
        return Decision(Route.ELIGIBLE, "classified_clear")
    return Decision(Route.HOLD, classification.value)
