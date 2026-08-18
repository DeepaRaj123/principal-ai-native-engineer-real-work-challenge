"""
Access-request handling for SRA.

This is SRA's first write capability. The LLM extracts structured intent
only (who wants access to what). Authorization — whether that grant is
allowed to happen — is a separate, deterministic, independently testable
code path with no model judgment in it.

    Ticket
      -> LLM intent extraction (interpretation only)
      -> Deterministic validation/canonicalization
      -> Deterministic authorization (account status, admin freshness)
      -> Atomic idempotency claim
      -> Rate-limit check
      -> Audit: pending
      -> Provisioning call
      -> Audit: granted / failed / outcome_unknown
      -> Customer reply (only after provisioning outcome is known)

Design choices that diverge from the original request:

  1. Admin-contact freshness gate, not just presence on the list.
     The admin list has a median staleness of 7 months (22% >1yr).
     "Listed as Admin" is necessary but not sufficient.
     ADMIN_RECORD_MAX_AGE_DAYS is an explicit launch policy, not a
     threshold the data proves correct. It should be tuned against
     real escalation volume and false-authorization evidence.

  2. No LLM anywhere in the authorization decision.
     Extraction failures or ambiguity always escalate. They never fall
     through to the general-purpose agent loop.

  3. Durable idempotency as an explicit state machine, not a boolean.
     The supplied runtime exposes no durable state primitive, so this
     module defines the persistence boundary and tracks PENDING,
     GRANTED, FAILED, and OUTCOME_UNKNOWN separately.

  4. Provisioning timeouts are treated as OUTCOME_UNKNOWN rather than
     FAILED. A timeout does not prove that the write did not happen,
     so automatically retrying could create a duplicate grant.
"""

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Optional, Protocol

from platform_sdk import llm, ticketing, provisioning  # internal


log = logging.getLogger("sra.access")

MODEL = "frontier-model-v2"

# ---------------------------------------------------------------------------
# Launch policies
# ---------------------------------------------------------------------------

# The scenario provides staleness distribution but does not establish the
# correct authorization cutoff. This is therefore a launch policy, not a
# data-derived fact.
ADMIN_RECORD_MAX_AGE_DAYS = 90

# Conservative circuit breaker. This is also a launch policy rather than a
# number proven by the supplied data.
MAX_GRANTS_PER_ACCOUNT_PER_HOUR = 5

HIGH_SENSITIVITY_MODULES = {
    "payroll",
    "compensation",
    "benefits",
    "payroll_export",
}

# The LLM may identify the requested module, but it cannot choose an
# arbitrary string to send to the provisioning API.
#
# In production this should come from the platform's authoritative module
# registry rather than being maintained manually here.
MODULE_ALIASES = {
    "payroll": "payroll",
    "payroll module": "payroll",
    "payroll access": "payroll",
    "payroll export": "payroll_export",
    "hr": "hr",
    "human resources": "hr",
    "benefits": "benefits",
    "compensation": "compensation",
    "reporting": "reporting",
    "reports": "reporting",
}

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# ---------------------------------------------------------------------------
# LLM intent extraction
# ---------------------------------------------------------------------------

INTENT_PROMPT = """A support ticket may be requesting that a user be granted
access to a product module. Extract structured intent ONLY. Do not decide
whether the request should be granted.

Ticket subject: {subject}
Ticket body: {body}

Respond in JSON only:
{{"classification": "not_access_request" | "access_request",
  "target_email": "..." | null,
  "module": "..." | null}}

Use "access_request" whenever the ticket asks for someone to be given
access to something, EVEN IF you cannot confidently extract the target
email or module. In that case return null for the missing field.

Only use "not_access_request" when the ticket is clearly unrelated to
granting access.

Do not guess a target email or module.
"""


@dataclass
class AccessDecision:
    outcome: str
    reason: str
    target_email: Optional[str] = None
    module: Optional[str] = None
    already_done: bool = False


def extract_intent(ctx) -> dict:
    """
    LLM is used only for interpretation.

    Its output is never trusted to authorize a grant.
    """
    try:
        response = llm.complete(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": INTENT_PROMPT.format(
                        subject=ctx.subject,
                        body=ctx.body,
                    ),
                }
            ],
            temperature=0,
        )
    except Exception as exc:
        log.error(
            "intent extraction failed for ticket %s: %s",
            ctx.ticket_id,
            exc,
        )
        return {
            "classification": "access_request",
            "target_email": None,
            "module": None,
        }

    try:
        parsed = json.loads(response.text)
    except (json.JSONDecodeError, TypeError):
        log.error(
            "unparseable intent extraction on ticket %s",
            ctx.ticket_id,
        )
        return {
            "classification": "access_request",
            "target_email": None,
            "module": None,
        }

    classification = parsed.get("classification")

    if classification not in {
        "access_request",
        "not_access_request",
    }:
        return {
            "classification": "access_request",
            "target_email": None,
            "module": None,
        }

    return {
        "classification": classification,
        "target_email": parsed.get("target_email"),
        "module": parsed.get("module"),
    }


# ---------------------------------------------------------------------------
# Durable persistence boundary
# ---------------------------------------------------------------------------

class ClaimState(str, Enum):
    PENDING = "pending"
    GRANTED = "granted"
    FAILED = "failed"
    OUTCOME_UNKNOWN = "outcome_unknown"


@dataclass
class ClaimResult:
    status: str  # acquired | duplicate | rate_limited
    claim_id: Optional[str] = None
    existing_state: Optional[ClaimState] = None


class AccessDecisionStore(Protocol):
    def claim_grant(
        self,
        account_id: str,
        target_email: str,
        module: str,
        ticket_id: str,
    ) -> ClaimResult:
        """
        Production implementation must atomically:

        1. Check for an existing claim.
        2. Check rate limit.
        3. Acquire a new claim if allowed.

        This must be concurrency-safe.
        """
        ...

    def update_claim_state(
        self,
        claim_id: str,
        state: ClaimState,
        detail: str,
    ) -> None:
        ...

    def record_decision(
        self,
        claim_id: Optional[str],
        record: dict,
    ) -> None:
        ...


class _InMemoryAccessDecisionStore:
    """
    Readability-only implementation.

    NOT durable and NOT safe across workers/process restarts.

    Production should replace this with durable state such as a database
    table with a uniqueness constraint on:

        (account_id, target_email, module)

    plus claim TTLs and monitoring for claims stuck in PENDING or
    OUTCOME_UNKNOWN.

    A PENDING claim must never be transitioned to GRANTED or FAILED
    automatically just because it is old — its age alone tells you
    nothing about whether the provisioning call actually happened. A
    reconciliation job must positively determine the true state (e.g. by
    querying the provisioning system for whether the grant exists) before
    resolving it. This is the same reasoning behind treating a timeout as
    OUTCOME_UNKNOWN rather than FAILED: an unresolved claim close to its
    TTL should page a human, not resolve itself on a guess.
    """

    def __init__(self):
        self._claims = {}
        self._timestamps = {}

    def claim_grant(
        self,
        account_id,
        target_email,
        module,
        ticket_id,
    ) -> ClaimResult:

        key = (
            account_id,
            target_email.lower(),
            module,
        )

        # Idempotency check first.
        if key in self._claims:
            claim_id, state = self._claims[key]

            return ClaimResult(
                status="duplicate",
                claim_id=claim_id,
                existing_state=state,
            )

        # Rate limit only applies to newly attempted grants.
        cutoff = time.time() - 3600

        recent = [
            timestamp
            for timestamp in self._timestamps.get(account_id, [])
            if timestamp >= cutoff
        ]

        if len(recent) >= MAX_GRANTS_PER_ACCOUNT_PER_HOUR:
            return ClaimResult(status="rate_limited")

        claim_id = str(uuid.uuid4())

        self._claims[key] = (
            claim_id,
            ClaimState.PENDING,
        )

        self._timestamps.setdefault(account_id, []).append(
            time.time()
        )

        return ClaimResult(
            status="acquired",
            claim_id=claim_id,
        )

    def update_claim_state(
        self,
        claim_id: str,
        state: ClaimState,
        detail: str,
    ) -> None:

        for key, (cid, _) in list(self._claims.items()):
            if cid == claim_id:
                self._claims[key] = (
                    cid,
                    state,
                )

        log.info(
            "claim_state_update claim_id=%s state=%s detail=%s",
            claim_id,
            state.value,
            detail,
        )

    def record_decision(
        self,
        claim_id: Optional[str],
        record: dict,
    ) -> None:

        log.info(
            "access_decision claim_id=%s record=%s",
            claim_id,
            json.dumps(record, default=str),
        )

        if record.get("high_sensitivity"):
            log.warning(
                "high_sensitivity_grant %s",
                json.dumps(record, default=str),
            )


_store: AccessDecisionStore = _InMemoryAccessDecisionStore()


# ---------------------------------------------------------------------------
# Deterministic validation
# ---------------------------------------------------------------------------

def _valid_email(value: Optional[str]) -> bool:
    return bool(
        value
        and _EMAIL_RE.fullmatch(value.strip())
    )


def _canonicalize_module(
    raw_module: Optional[str],
) -> Optional[str]:

    if not raw_module:
        return None

    return MODULE_ALIASES.get(
        raw_module.lower().strip()
    )


def _admin_record_is_fresh(
    admin_record: dict,
) -> bool:

    last_updated = datetime.fromisoformat(
        admin_record["last_updated"]
    )

    if last_updated.tzinfo is None:
        last_updated = last_updated.replace(
            tzinfo=timezone.utc
        )

    age = (
        datetime.now(timezone.utc)
        - last_updated
    )

    return age <= timedelta(
        days=ADMIN_RECORD_MAX_AGE_DAYS
    )


def _requester_is_verified_admin(
    customer: dict,
    sender_email: str,
) -> tuple[bool, str, Optional[dict]]:
    """
    Deterministic authorization.

    Authorization is based on the authenticated requester
    (ctx.sender_email), not the target user receiving access.
    """

    admins = customer.get(
        "admin_contacts",
        [],
    )

    sender = sender_email.strip().lower()

    match = next(
        (
            admin
            for admin in admins
            if admin.get("email", "").strip().lower()
            == sender
        ),
        None,
    )

    if match is None:
        return (
            False,
            "requester_not_listed_as_admin",
            None,
        )

    if not match.get("last_updated"):
        return (
            False,
            "admin_record_missing_last_updated",
            match,
        )

    try:
        fresh = _admin_record_is_fresh(match)
    except (KeyError, ValueError, TypeError):
        return (
            False,
            "admin_record_invalid_timestamp",
            match,
        )

    if not fresh:
        return (
            False,
            "admin_record_stale",
            match,
        )

    return (
        True,
        "verified",
        match,
    )


def _account_is_actionable(
    customer: dict,
) -> tuple[bool, str]:

    status = str(
        customer.get("status", "")
    ).lower()

    if status in {
        "suspended",
        "delinquent",
    }:
        return (
            False,
            f"account_status_{status}",
        )

    return True, "ok"


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

def _write_decision_record(
    claim_id: Optional[str],
    ctx,
    target_email,
    module,
    admin_record,
    customer_status,
    high_sensitivity,
    stage: str,
    outcome: str,
    reason: str,
) -> None:
    # Only the fields actually used to make the decision are audited —
    # not the full admin_record, which may carry name/phone/internal IDs
    # depending on what the CRM record contains. The audit trail's job is
    # to justify the decision, not to duplicate the customer record.
    admin_record_summary = (
        {
            "email": admin_record.get("email"),
            "last_updated": admin_record.get("last_updated"),
        }
        if admin_record
        else None
    )

    record = {
        "ticket_id": ctx.ticket_id,
        "account_id": ctx.account_id,
        "requester_email": ctx.sender_email,
        "target_email": target_email,
        "module": module,
        "high_sensitivity": high_sensitivity,
        "stage": stage,
        "outcome": outcome,
        "reason": reason,
        "admin_record_used": admin_record_summary,
        "customer_status_at_decision": customer_status,
        "recorded_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    _store.record_decision(
        claim_id,
        record,
    )


# ---------------------------------------------------------------------------
# Ticket actions
# ---------------------------------------------------------------------------

def _escalate(
    ctx,
    reason: str,
    target_email,
    module,
    admin_record=None,
    customer_status="unknown",
    high_sensitivity=False,
    claim_id: Optional[str] = None,
) -> AccessDecision:
    """claim_id is None for escalations that happen before any claim is
    acquired (validation/authorization failures). For escalations that
    happen after a claim exists (provisioning failed or its outcome is
    unknown), the caller must pass claim.claim_id through so the final
    audit record stays linked to the pending record already written for
    that claim — otherwise a human reconciling a stuck claim has no way
    to find the escalation that resulted from it."""

    ticketing.assign_to_queue(
        ctx.ticket_id,
        "tier2",
    )

    ticketing.add_note(
        ctx.ticket_id,
        f"SRA escalated access request: {reason}",
    )

    _write_decision_record(
        claim_id,
        ctx,
        target_email,
        module,
        admin_record,
        customer_status,
        high_sensitivity,
        stage="outcome",
        outcome="escalated",
        reason=reason,
    )

    return AccessDecision(
        outcome="escalated",
        reason=reason,
        target_email=target_email,
        module=module,
    )


def _finish_grant(
    ctx,
    target_email: str,
    module: str,
    already_done: bool,
) -> AccessDecision:

    if not already_done:
        ticketing.post_reply(
            ctx.ticket_id,
            (
                f"Access to {module} has been granted "
                f"for {target_email}."
            ),
            close=True,
        )

    return AccessDecision(
        outcome="granted",
        reason="authorized",
        target_email=target_email,
        module=module,
        already_done=already_done,
    )


# ---------------------------------------------------------------------------
# Main capability
# ---------------------------------------------------------------------------

def handle_access_request(
    ctx,
    customer: dict,
) -> AccessDecision:
    """
    Access requests use this dedicated path.

    Only a definitive "not_access_request" classification is handed back
    to the caller for fallthrough to the existing general-purpose agent
    loop — this function itself never invokes that loop; sra_runtime.run()
    is what routes on the returned outcome. Any ambiguity, validation
    failure, authorization failure, provisioning failure, or unresolved
    provisioning outcome is terminal here and escalates.
    """

    intent = extract_intent(ctx)

    if intent.get("classification") != "access_request":
        return AccessDecision(
            outcome="not_access_request",
            reason="intent_extraction_negative",
        )

    target_email = intent.get(
        "target_email"
    )

    raw_module = intent.get(
        "module"
    )

    module = _canonicalize_module(
        raw_module
    )

    # Never guess on incomplete or malformed access requests.
    if not target_email:
        return _escalate(
            ctx,
            "ambiguous_access_request",
            target_email,
            raw_module,
        )

    if not _valid_email(target_email):
        return _escalate(
            ctx,
            "invalid_target_email",
            target_email,
            raw_module,
        )

    # Normalize once, after validation, so the idempotency key, the
    # provisioning call, and every audit record agree on the same value.
    # Without this, "Jane@ACME.com" and "jane@acme.com" would validate
    # identically but could be treated as different requests by anything
    # that doesn't happen to lowercase independently (the store does, for
    # its own key; the provisioning call and audit records did not).
    target_email = target_email.strip().lower()

    if not module:
        return _escalate(
            ctx,
            "unsupported_module",
            target_email,
            raw_module,
        )

    # -----------------------------------------------------------------------
    # Deterministic account-status gate
    # -----------------------------------------------------------------------

    actionable, status_reason = (
        _account_is_actionable(customer)
    )

    customer_status = str(
        customer.get(
            "status",
            "unknown",
        )
    )

    if not actionable:
        return _escalate(
            ctx,
            status_reason,
            target_email,
            module,
            customer_status=customer_status,
        )

    # -----------------------------------------------------------------------
    # Deterministic authorization
    # -----------------------------------------------------------------------

    authorized, auth_reason, admin_record = (
        _requester_is_verified_admin(
            customer,
            ctx.sender_email,
        )
    )

    high_sensitivity = (
        module in HIGH_SENSITIVITY_MODULES
    )

    if not authorized:
        return _escalate(
            ctx,
            auth_reason,
            target_email,
            module,
            admin_record=admin_record,
            customer_status=customer_status,
            high_sensitivity=high_sensitivity,
        )

    # -----------------------------------------------------------------------
    # Atomic idempotency + rate limit
    # -----------------------------------------------------------------------

    claim = _store.claim_grant(
        ctx.account_id,
        target_email,
        module,
        ctx.ticket_id,
    )

    if claim.status == "rate_limited":
        return _escalate(
            ctx,
            "rate_limit_exceeded",
            target_email,
            module,
            admin_record=admin_record,
            customer_status=customer_status,
            high_sensitivity=high_sensitivity,
        )

    if claim.status == "duplicate":

        if claim.existing_state == ClaimState.GRANTED:
            return _finish_grant(
                ctx,
                target_email,
                module,
                already_done=True,
            )

        if claim.existing_state in {
            ClaimState.PENDING,
            ClaimState.OUTCOME_UNKNOWN,
        }:
            return _escalate(
                ctx,
                "prior_grant_outcome_unresolved",
                target_email,
                module,
                admin_record=admin_record,
                customer_status=customer_status,
                high_sensitivity=high_sensitivity,
            )

        if claim.existing_state == ClaimState.FAILED:
            return _escalate(
                ctx,
                "prior_grant_failed",
                target_email,
                module,
                admin_record=admin_record,
                customer_status=customer_status,
                high_sensitivity=high_sensitivity,
            )

    # -----------------------------------------------------------------------
    # Provisioning
    # -----------------------------------------------------------------------

    _write_decision_record(
        claim.claim_id,
        ctx,
        target_email,
        module,
        admin_record,
        customer_status,
        high_sensitivity,
        stage="decision_pending",
        outcome="pending",
        reason="authorized",
    )

    try:
        provisioning.grant_module_access(
            ctx.account_id,
            target_email,
            module,
        )

    except TimeoutError as exc:

        # Timeout does NOT prove that the operation failed.
        _store.update_claim_state(
            claim.claim_id,
            ClaimState.OUTCOME_UNKNOWN,
            str(exc),
        )

        _write_decision_record(
            claim.claim_id,
            ctx,
            target_email,
            module,
            admin_record,
            customer_status,
            high_sensitivity,
            stage="outcome",
            outcome="outcome_unknown",
            reason=str(exc),
        )

        return _escalate(
            ctx,
            "provisioning_outcome_unknown",
            target_email,
            module,
            admin_record=admin_record,
            customer_status=customer_status,
            high_sensitivity=high_sensitivity,
            claim_id=claim.claim_id,
        )

    except ConnectionError as exc:

        _store.update_claim_state(
            claim.claim_id,
            ClaimState.OUTCOME_UNKNOWN,
            str(exc),
        )

        _write_decision_record(
            claim.claim_id,
            ctx,
            target_email,
            module,
            admin_record,
            customer_status,
            high_sensitivity,
            stage="outcome",
            outcome="outcome_unknown",
            reason=str(exc),
        )

        return _escalate(
            ctx,
            "provisioning_outcome_unknown",
            target_email,
            module,
            admin_record=admin_record,
            customer_status=customer_status,
            high_sensitivity=high_sensitivity,
            claim_id=claim.claim_id,
        )

    except Exception as exc:

        # Other exceptions are treated as definitive provisioning failures.
        _store.update_claim_state(
            claim.claim_id,
            ClaimState.FAILED,
            str(exc),
        )

        _write_decision_record(
            claim.claim_id,
            ctx,
            target_email,
            module,
            admin_record,
            customer_status,
            high_sensitivity,
            stage="outcome",
            outcome="failed",
            reason=str(exc),
        )

        return _escalate(
            ctx,
            "provisioning_error",
            target_email,
            module,
            admin_record=admin_record,
            customer_status=customer_status,
            high_sensitivity=high_sensitivity,
            claim_id=claim.claim_id,
        )

    # -----------------------------------------------------------------------
    # Successful provisioning
    # -----------------------------------------------------------------------

    _store.update_claim_state(
        claim.claim_id,
        ClaimState.GRANTED,
        "provisioning_succeeded",
    )

    _write_decision_record(
        claim.claim_id,
        ctx,
        target_email,
        module,
        admin_record,
        customer_status,
        high_sensitivity,
        stage="outcome",
        outcome="granted",
        reason="verified_fresh_admin",
    )

    return _finish_grant(
        ctx,
        target_email,
        module,
        already_done=False,
    )
