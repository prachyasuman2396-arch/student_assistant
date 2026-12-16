"""Per-provider circuit breaker shared by every request (the router is built once).

closed     -> calls go through; consecutive failures are counted.
open       -> after ``failure_threshold`` consecutive failures; the provider is skipped
              until ``cooldown_seconds`` have passed.
half_open  -> after the cooldown one probe call is allowed; success closes the circuit,
              failure opens it for another cooldown.
"""
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional

CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"


@dataclass
class _Circuit:
    failures: int = 0
    opened_at: Optional[float] = None
    probe_in_flight: bool = False


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 30.0,
                 clock: Callable[[], float] = time.monotonic):
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._circuits: Dict[str, _Circuit] = {}
        self._lock = threading.Lock()

    def _get(self, provider: str) -> _Circuit:
        return self._circuits.setdefault(provider.lower(), _Circuit())

    def state(self, provider: str) -> str:
        with self._lock:
            c = self._get(provider)
            if c.opened_at is None:
                return CLOSED
            return HALF_OPEN if self._clock() - c.opened_at >= self.cooldown_seconds else OPEN

    def available(self, provider: str) -> bool:
        state = self.state(provider)
        if state == CLOSED:
            return True
        if state == HALF_OPEN:
            with self._lock:
                return not self._get(provider).probe_in_flight
        return False

    def begin(self, provider: str) -> None:
        """Call right before using the provider; marks the half-open probe."""
        if self.state(provider) == HALF_OPEN:
            with self._lock:
                self._get(provider).probe_in_flight = True

    def record_success(self, provider: str) -> None:
        with self._lock:
            self._circuits[provider.lower()] = _Circuit()

    def record_failure(self, provider: str) -> None:
        with self._lock:
            c = self._get(provider)
            c.probe_in_flight = False
            if c.opened_at is not None:  # failed probe (or failure while open): new cooldown
                c.opened_at = self._clock()
                return
            c.failures += 1
            if c.failures >= self.failure_threshold:
                c.opened_at = self._clock()

    def trip(self, provider: str) -> None:
        """Immediately open the circuit (e.g. deterministic daily quota exhaustion or 404)."""
        with self._lock:
            c = self._get(provider)
            c.probe_in_flight = False
            c.failures = self.failure_threshold
            c.opened_at = self._clock()

    def snapshot(self) -> Dict[str, str]:
        return {p: self.state(p) for p in list(self._circuits)}
