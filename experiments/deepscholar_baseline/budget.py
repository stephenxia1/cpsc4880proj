"""One shared physical-attempt ledger, independent of LOTUS/Agents statistics."""

from dataclasses import asdict, dataclass
import threading


class GuardError(RuntimeError):
    """Fail closed; never reinterpret a guard failure as evidence."""


class ProviderUnavailable(GuardError):
    """Terminal provider condition, not a model-correctable tool error."""


class BudgetExhausted(GuardError):
    """A normal handoff condition, not a provider or accounting failure."""


@dataclass(frozen=True)
class MatchedLimits:
    total_model_tokens: int = 300000
    context_tokens: int = 40960
    output_tokens: int = 4096
    synthesis_reserve_tokens: int = 25000
    model_calls: None = None
    retrieval_calls: None = None

    def __post_init__(self):
        for value in (self.total_model_tokens, self.context_tokens,
                      self.output_tokens, self.synthesis_reserve_tokens):
            if type(value) is not int or value <= 0:
                raise ValueError("Matched token bounds must be positive integers")
        if not self.output_tokens < self.synthesis_reserve_tokens < self.total_model_tokens:
            raise ValueError("Invalid synthesis reserve")
        if self.output_tokens >= self.context_tokens:
            raise ValueError("Invalid context/output bounds")
        if self.model_calls is not None or self.retrieval_calls is not None:
            raise ValueError("Matched mode uses tokens, not arbitrary call caps")


@dataclass(frozen=True)
class Limits:
    total_model_tokens: int
    model_calls: int
    retrieval_calls: int
    context_tokens: int
    output_tokens: int

    def __post_init__(self):
        for value in asdict(self).values():
            if type(value) is not int or value <= 0:
                raise ValueError("All resource limits must be positive integers")
        if self.output_tokens >= self.context_tokens:
            raise ValueError("Output allowance must be below backend context length")
        if self.total_model_tokens < self.context_tokens + self.output_tokens:
            raise ValueError("Budget must admit at least one conservative model reservation")


@dataclass(frozen=True)
class ObservationLimits:
    """Record normal pipeline use without a shared call/token/retrieval cap."""
    context_tokens: int
    output_tokens: int
    total_model_tokens: None = None
    model_calls: None = None
    retrieval_calls: None = None

    def __post_init__(self):
        if (type(self.context_tokens) is not int or type(self.output_tokens) is not int
                or not 0 < self.output_tokens < self.context_tokens):
            raise ValueError("Explicit valid backend context/output bounds are required")
        if any(x is not None for x in (self.total_model_tokens, self.model_calls, self.retrieval_calls)):
            raise ValueError("Observation mode has no shared resource caps")


class Ledger:
    """Serialize physical inference and reserve an upper bound before dispatch.

    Local vLLM's advertised context limit bounds prompt tokens. Reserve that
    ENTIRE limit plus the capped output allowance, then refund from reported
    usage. This avoids relying on a guessed tokenizer/chat-template count.
    It can leave headroom unused; report that separately from actual usage.
    Unknown/failed usage is charged at the full reservation, never refunded.
    """

    def __init__(self, limits: Limits, journal=None):
        self.limits = limits
        self.lock = threading.RLock()
        self.model_calls = 0
        self.retrieval_calls = 0
        self.charged_tokens = 0
        self.reported_tokens = 0
        self.events = []
        self.fatal = None
        self.journal = journal

    def _record(self, phase):
        if self.journal:
            self.journal({"phase": phase, **self.snapshot()})

    def _check(self):
        if self.fatal:
            raise GuardError(self.fatal)

    def provider_failure(self, metadata):
        with self.lock:
            self.fatal = f"Provider unavailable: {metadata.get('provider')} ({metadata.get('status') or metadata.get('error_type')})"
            self.events.append({"kind": "provider_failure", **metadata})
            self._record("provider_failed")
        raise ProviderUnavailable(self.fatal)

    def retrieval(self, kind):
        with self.lock:
            self._check()
            if self.limits.retrieval_calls is not None and self.retrieval_calls >= self.limits.retrieval_calls:
                self.fatal = "Retrieval budget exhausted"
                raise GuardError(self.fatal)
            self.retrieval_calls += 1
            self.events.append({"kind": kind, "retrieval_attempt": self.retrieval_calls})
            self._record("retrieval_dispatch")

    def infer(self, requested_output: int, dispatch):
        if self.limits.total_model_tokens is None:
            return self._observe(requested_output, dispatch)
        with self.lock:
            self._check()
            allowance = min(requested_output, self.limits.output_tokens)
            if self.limits.total_model_tokens is not None:
                remaining = self.limits.total_model_tokens - self.charged_tokens
                allowance = min(allowance, remaining - self.limits.context_tokens)
            if allowance <= 0 or (self.limits.model_calls is not None and self.model_calls >= self.limits.model_calls):
                self.fatal = "Model budget exhausted (including required reservation headroom)"
                raise GuardError(self.fatal)
            reserved = self.limits.context_tokens + allowance
            self.model_calls += 1
            self.charged_tokens += reserved
            event = {"kind": "model", "attempt": self.model_calls, "reserved_tokens": reserved,
                     "output_allowance": allowance, "status": "dispatched"}
            self.events.append(event)
            self._record("model_dispatch")
            try:
                response = dispatch(allowance)
                usage = response.get("usage", {})
                prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
                if any(type(x) is not int or x < 0 for x in (prompt, completion)):
                    raise GuardError("Missing/invalid model usage; full reservation charged")
                if prompt > self.limits.context_tokens or completion > allowance:
                    raise GuardError("Backend exceeded verified input/output bounds")
                if usage.get("total_tokens") != prompt + completion:
                    raise GuardError("Inconsistent model usage")
                self.charged_tokens -= reserved - prompt - completion
                self.reported_tokens += prompt + completion
                event.update(status="completed", prompt_tokens=prompt, completion_tokens=completion)
                self._record("model_completed")
                return response
            except Exception as exc:
                # Latch the error: upstream has retry/catch paths. They may not
                # dispatch more inference after ambiguous consumption.
                self.fatal = "Model dispatch failed or returned unverifiable usage"
                event.update(status="failed", error_type=type(exc).__name__)
                self._record("model_failed")
                raise GuardError(self.fatal) from exc

    def _observe(self, requested_output, dispatch):
        # Preserve LOTUS's concurrent batching in profiling mode. Only ledger
        # updates are locked; inference is not artificially serialized.
        allowance = min(requested_output, self.limits.output_tokens)
        with self.lock:
            self._check()
            if allowance <= 0:
                raise GuardError("Invalid output allowance")
            reserved = self.limits.context_tokens + allowance
            self.model_calls += 1
            self.charged_tokens += reserved
            event = {"kind": "model", "attempt": self.model_calls, "reserved_tokens": reserved,
                     "output_allowance": allowance, "status": "dispatched"}
            self.events.append(event)
            self._record("model_dispatch")
        try:
            response = dispatch(allowance)
            usage = response.get("usage", {})
            prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
            if (any(type(x) is not int or x < 0 for x in (prompt, completion))
                    or prompt > self.limits.context_tokens or completion > allowance
                    or usage.get("total_tokens") != prompt + completion):
                raise GuardError("Invalid or out-of-bounds model usage")
            with self.lock:
                self.charged_tokens -= reserved - prompt - completion
                self.reported_tokens += prompt + completion
                event.update(status="completed", prompt_tokens=prompt, completion_tokens=completion)
                self._record("model_completed")
            return response
        except Exception as exc:
            with self.lock:
                self.fatal = "Model dispatch failed or returned unverifiable usage"
                event.update(status="failed", error_type=type(exc).__name__)
                self._record("model_failed")
            raise GuardError(self.fatal) from exc

    def snapshot(self):
        with self.lock:
            return {
                "limits": asdict(self.limits), "model_calls": self.model_calls,
                "retrieval_calls": self.retrieval_calls,
                "charged_tokens": self.charged_tokens, "reported_tokens": self.reported_tokens,
                "fatal": self.fatal, "events": list(self.events),
                "reservation_policy": "backend_context_plus_capped_output_then_refund",
                "shared_resource_caps_enforced": self.limits.total_model_tokens is not None,
            }


class MatchedLedger(Ledger):
    """Reserve exact backend-rendered prompt counts, including concurrent work.

    A denied reservation consumes nothing and does not poison synthesis. Failed
    dispatches retain their reservation and latch the inherited fatal guard.
    """
    def __init__(self, limits, journal=None, *, acquisition_limit=4):
        super().__init__(limits, journal)
        self.condition = threading.Condition(self.lock)
        self.in_flight = 0
        self.denial_reason = None
        self.stage = "search"
        self.exhausted = False
        self.acquisition_queries = 0
        self.acquisition_limit = acquisition_limit

    def set_stage(self, stage):
        with self.condition:
            while self.in_flight:
                self.condition.wait()
            self._check()
            self.stage = stage
            self.exhausted = False
            self.denial_reason = None

    def acquire_query(self):
        with self.lock:
            self._check()
            if self.acquisition_queries >= self.acquisition_limit:
                raise BudgetExhausted("Acquisition query limit reached")
            self.acquisition_queries += 1
            self._record("acquisition_query")

    def infer(self, requested_output, dispatch, *, prompt_tokens=None):
        if type(prompt_tokens) is not int or prompt_tokens < 0:
            raise GuardError("Exact backend prompt count required")
        with self.condition:
            while True:
                self._check()
                reserve = 0 if self.stage == "synthesis" else self.limits.synthesis_reserve_tokens
                available = self.limits.total_model_tokens - reserve - self.charged_tokens
                allowance = min(requested_output, self.limits.output_tokens)
                if (allowance > 0 and prompt_tokens + allowance <= self.limits.context_tokens
                        and prompt_tokens + allowance <= available):
                    break
                if self.in_flight:
                    self.condition.wait()
                    continue
                self.exhausted = True
                self.denial_reason = ("report_budget" if 0 < allowance and
                                      prompt_tokens + allowance <= self.limits.context_tokens
                                      else "per_call_limit")
                self._record("budget_handoff")
                raise BudgetExhausted("Insufficient tokens; hand off to synthesis")
            reserved = prompt_tokens + allowance
            self.charged_tokens += reserved
            self.in_flight += 1
            self.model_calls += 1
            event = {"kind": "model", "attempt": self.model_calls,
                     "stage": self.stage, "reserved_tokens": reserved,
                     "prompt_reservation": prompt_tokens, "output_allowance": allowance,
                     "status": "dispatched"}
            self.events.append(event)
            self._record("model_dispatch")
        try:
            response = dispatch(allowance)
            usage = response.get("usage", {})
            p, c = usage.get("prompt_tokens"), usage.get("completion_tokens")
            if (type(p) is not int or type(c) is not int or p != prompt_tokens
                    or not 0 <= c <= allowance or usage.get("total_tokens") != p + c):
                raise GuardError("Backend tokenize/usage mismatch")
            with self.condition:
                self.charged_tokens -= reserved - p - c
                self.reported_tokens += p + c
                event.update(status="completed", prompt_tokens=p, completion_tokens=c)
                self._record("model_completed")
            return response
        except Exception as exc:
            with self.condition:
                self.fatal = "Model dispatch failed or returned unverifiable usage"
                event.update(status="failed", error_type=type(exc).__name__)
                self._record("model_failed")
            raise GuardError(self.fatal) from exc
        finally:
            with self.condition:
                self.in_flight -= 1
                self.condition.notify_all()

    def snapshot(self):
        with self.lock:
            return {**super().snapshot(),
                    "denial_reason": self.denial_reason,
                    "reservation_policy": "backend_tokenize_exact_prompt_plus_output",
                    "stage": self.stage, "acquisition_queries": self.acquisition_queries,
                    "budget_handoff": self.exhausted}
