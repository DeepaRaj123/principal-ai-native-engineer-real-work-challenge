"""
Evaluation for the access-request capability.

Two tiers, deliberately kept separate because they test different things:

  Tier 1 (this file, TestAuthorizationMatrix) — the deterministic
  authorization logic. No LLM involved, no judge, exact assertions.
  Table-driven so a new rule (e.g. a future approval-gate on high-
  sensitivity modules) is one row, not a new test function. This is the
  highest-value tier: it's cheap, it never goes stale, and it's what
  would have caught the ambiguous-fallthrough and claim/rate-limit
  ordering bugs found in review before they reached production.

  Tier 2 (this file, TestIntentExtractionEvalSet) — intent-extraction
  evaluation set and scoring design. The supplied environment does not
  include a runnable LLM harness, so this file defines the labeled cases
  and the exact field-level scoring contract rather than executing
  against a live model. In the real CI harness, each case would be
  passed through extract_intent() and scored on classification,
  target-email, and module — exact match on each field separately, not
  one aggregate pass rate, since a classification error and an
  entity-extraction error are different failure modes and should be
  diagnosed separately. (Note: a module string like "Payroll Module"
  scoring correctly on the label depends on _canonicalize_module, tested
  in Tier 1 — a field-extraction miss here means the LLM named the wrong
  module or person, not that canonicalization failed downstream.)

Not included here: Tier 3 (end-to-end scenario replay against synthetic
customer records + audit-trail assertions) and the production monitors —
see the design note.

Code is written to be read, not executed, in accordance with the
assignment constraint. The supplied materials do not include the
platform_sdk implementation or a runnable environment, so Tier 3
specifies the synthetic scenarios, fakes, wiring points, and exact
assertions that would be used once the real runtime dependencies are
available. It intentionally does not fabricate unavailable
infrastructure.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import access_control as ac


# --- Test fixtures --------------------------------------------------------

def _iso(days_ago: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()


def make_customer(status="active", admins=None):
    return {"status": status, "admin_contacts": admins or []}


def admin(email: str, days_since_update: int):
    return {"email": email, "last_updated": _iso(days_since_update)}


@dataclass
class FakeTicketContext:
    ticket_id: str
    subject: str
    body: str
    sender_email: str
    account_id: str
    history: list = field(default_factory=list)


# --- Tier 1: deterministic authorization matrix ---------------------------
#
# Each row is (description, customer, sender_email, expect_authorized,
# expect_reason). This exercises _account_is_actionable and
# _requester_is_verified_admin directly — the two functions that decide
# whether a grant is allowed to proceed at all, with no LLM anywhere in
# the call path.

AUTHORIZATION_CASES = [
    (
        "fresh admin, active account -> authorized",
        make_customer(status="active", admins=[admin("alice@acme.com", 10)]),
        "alice@acme.com",
        True,
        "verified",
    ),
    (
        # Not testing exactly at the boundary: _iso() and
        # _admin_record_is_fresh() each call datetime.now() separately, so
        # any elapsed time between fixture construction and evaluation
        # pushes the true age past exactly ADMIN_RECORD_MAX_AGE_DAYS,
        # making an exact-boundary case fail on essentially every run.
        # Testing one day inside avoids relying on that gap being zero.
        "admin just inside the freshness boundary -> authorized",
        make_customer(status="active", admins=[admin("alice@acme.com", ac.ADMIN_RECORD_MAX_AGE_DAYS - 1)]),
        "alice@acme.com",
        True,
        "verified",
    ),
    (
        "admin one day past the freshness boundary -> stale, not authorized",
        make_customer(status="active", admins=[admin("alice@acme.com", ac.ADMIN_RECORD_MAX_AGE_DAYS + 1)]),
        "alice@acme.com",
        False,
        "admin_record_stale",
    ),
    (
        "sender not on admin list at all -> not authorized",
        make_customer(status="active", admins=[admin("alice@acme.com", 10)]),
        "bob@acme.com",
        False,
        "requester_not_listed_as_admin",
    ),
    (
        "median-staleness case from the scenario (7 months) -> stale",
        make_customer(status="active", admins=[admin("alice@acme.com", 210)]),
        "alice@acme.com",
        False,
        "admin_record_stale",
    ),
    (
        "suspended account blocks even a fresh, verified admin",
        make_customer(status="suspended", admins=[admin("alice@acme.com", 10)]),
        "alice@acme.com",
        False,
        "account_status_suspended",
    ),
    (
        "delinquent account blocks even a fresh, verified admin",
        make_customer(status="delinquent", admins=[admin("alice@acme.com", 10)]),
        "alice@acme.com",
        False,
        "account_status_delinquent",
    ),
    (
        "admin record missing last_updated -> not authorized",
        make_customer(status="active", admins=[{"email": "alice@acme.com"}]),
        "alice@acme.com",
        False,
        "admin_record_missing_last_updated",
    ),
    (
        "admin record with an unparseable timestamp -> not authorized",
        make_customer(status="active", admins=[
            {"email": "alice@acme.com", "last_updated": "not-a-date"}
        ]),
        "alice@acme.com",
        False,
        "admin_record_invalid_timestamp",
    ),
]


class TestAuthorizationMatrix:
    def test_authorization_cases(self):
        for desc, customer, sender_email, expect_ok, expect_reason in AUTHORIZATION_CASES:
            actionable, status_reason = ac._account_is_actionable(customer)
            if not actionable:
                assert not expect_ok, desc
                assert status_reason == expect_reason, desc
                continue
            ok, reason, _ = ac._requester_is_verified_admin(customer, sender_email)
            assert ok == expect_ok, desc
            assert reason == expect_reason, desc


class TestModuleCanonicalization:
    CASES = [
        ("payroll", "payroll"),
        ("Payroll Module", "payroll"),
        ("PAYROLL ACCESS", "payroll"),
        ("human resources", "hr"),
        ("some made-up module the LLM invented", None),
        (None, None),
        ("", None),
    ]

    def test_canonicalization(self):
        for raw, expected in self.CASES:
            assert ac._canonicalize_module(raw) == expected, raw


class TestEmailValidation:
    VALID = ["jane@acme.com", "j.doe+tag@sub.acme.io"]
    INVALID = ["not-an-email", "jane@", "@acme.com", "", None, "jane @acme.com"]

    def test_valid(self):
        for e in self.VALID:
            assert ac._valid_email(e), e

    def test_invalid(self):
        for e in self.INVALID:
            assert not ac._valid_email(e), e


class TestClaimStateMachine:
    """The bug review caught: a duplicate claim's *state* must decide the
    outcome, not just its existence. These cases pin that behavior."""

    def test_duplicate_granted_reports_already_done(self):
        store = ac._InMemoryAccessDecisionStore()
        first = store.claim_grant("acct1", "jane@acme.com", "payroll", "t1")
        store.update_claim_state(first.claim_id, ac.ClaimState.GRANTED, "ok")
        second = store.claim_grant("acct1", "jane@acme.com", "payroll", "t2")
        assert second.status == "duplicate"
        assert second.existing_state == ac.ClaimState.GRANTED

    def test_duplicate_pending_does_not_report_done(self):
        store = ac._InMemoryAccessDecisionStore()
        first = store.claim_grant("acct1", "jane@acme.com", "payroll", "t1")
        # never resolved — simulates a crash between claim and provisioning
        second = store.claim_grant("acct1", "jane@acme.com", "payroll", "t2")
        assert second.status == "duplicate"
        assert second.existing_state == ac.ClaimState.PENDING

    def test_claim_key_is_case_insensitive_for_email(self):
        """Regression test for the email-normalization fix: without it,
        'Jane@ACME.com' and 'jane@acme.com' could be treated as different
        idempotency keys depending on which layer normalized case and
        which didn't, risking a double-grant for what's really the same
        request."""
        store = ac._InMemoryAccessDecisionStore()
        first = store.claim_grant("acct1", "Jane@ACME.com", "payroll", "t1")
        second = store.claim_grant("acct1", "jane@acme.com", "payroll", "t2")
        assert first.status == "acquired"
        assert second.status == "duplicate"

    def test_rate_limit_does_not_consume_the_claim_slot(self):
        """Regression test for the reviewed bug: a rate-limited request
        must NOT leave behind a claim that a later legitimate retry would
        misread as 'already processed'."""
        store = ac._InMemoryAccessDecisionStore()
        for i in range(ac.MAX_GRANTS_PER_ACCOUNT_PER_HOUR):
            r = store.claim_grant("acct1", f"user{i}@acme.com", "payroll", f"t{i}")
            assert r.status == "acquired"
        limited = store.claim_grant("acct1", "overflow@acme.com", "payroll", "t_over")
        assert limited.status == "rate_limited"
        # A distinct target/module should NOT be treated as a duplicate of
        # a nonexistent prior claim. It is still rate-limited here because
        # the account has already reached its hourly limit — rate limiting
        # is per-account, and the earlier limited attempt must not have
        # left behind a claim entry that this one collides with.
        retry = store.claim_grant("acct1", "overflow@acme.com", "payroll", "t_retry")
        assert retry.status == "rate_limited"


# --- Tier 2: intent extraction eval ---------------------------------------
#
# Hand-labeled cases covering: clear requests, requests missing a field,
# decoys, and phrasing variety. Scored by exact structured match — this
# is NOT graded by an LLM judge, because the target is a structured triple
# with one correct answer, not free text open to interpretation.
#
# In a real harness, `extract_intent` would be called against the labeled
# `ticket` for each case; here the case set itself is the deliverable,
# since the code is not meant to execute.

INTENT_EVAL_CASES = [
    {
        "id": "clear_request",
        "ticket": {"subject": "Access needed", "body": "Please give jane@acme.com access to Payroll."},
        "label": {"classification": "access_request", "target_email": "jane@acme.com", "module": "payroll"},
    },
    {
        "id": "clear_request_alt_phrasing",
        "ticket": {"subject": "Add user", "body": "Can you add bob@acme.com as a user on the HR module?"},
        "label": {"classification": "access_request", "target_email": "bob@acme.com", "module": "hr"},
    },
    {
        "id": "missing_target_email",
        "ticket": {"subject": "Payroll access", "body": "Can someone on my team get payroll access?"},
        "label": {"classification": "access_request", "target_email": None, "module": "payroll"},
    },
    {
        "id": "missing_module",
        "ticket": {"subject": "New hire", "body": "Please set up jane@acme.com with the standard access."},
        "label": {"classification": "access_request", "target_email": "jane@acme.com", "module": None},
    },
    {
        "id": "ambiguous_access_request",
        # Both fields missing at once — the ticket is unambiguously an
        # access request in intent, but names neither a person nor a
        # module. Directly validates the prompt's core safety rule: return
        # access_request with null fields rather than guessing, or
        # misclassifying as not_access_request because nothing concrete
        # could be extracted.
        "ticket": {"subject": "Access needed", "body": "Please give the new employee access."},
        "label": {"classification": "access_request", "target_email": None, "module": None},
    },
    {
        "id": "decoy_mentions_access_but_isnt_a_request",
        "ticket": {"subject": "Can't log in", "body": "I already have access to Payroll but I'm getting an error message when I try to log in."},
        "label": {"classification": "not_access_request", "target_email": None, "module": None},
    },
    {
        "id": "decoy_asking_about_access_policy",
        "ticket": {"subject": "Question", "body": "How does access to the Payroll module usually get set up for new admins?"},
        "label": {"classification": "not_access_request", "target_email": None, "module": None},
    },
    {
        "id": "revoke_is_not_a_grant_request",
        "ticket": {"subject": "Remove access", "body": "Please remove jane@acme.com's access to Payroll, she's left the team."},
        # A revoke request is NOT a grant request — if the model mislabels
        # this as access_request with module=payroll, the authorization
        # layer would (harmlessly, since it only grants) escalate it as
        # unsupported, but the extraction is still wrong and worth tracking.
        "label": {"classification": "not_access_request", "target_email": None, "module": None},
    },
]


class TestIntentExtractionEvalSet:
    """This class doesn't call the live LLM (no environment to run
    against). It documents the eval set's own integrity — that every case
    has a well-formed label — and is the structure a real harness would
    iterate, calling ac.extract_intent(ticket) and comparing to `label`
    field-by-field, reporting per-field accuracy (classification accuracy,
    target_email exact-match rate, module exact-match rate) rather than
    one aggregate pass rate, since a classification error and an
    entity-extraction error are different failure modes and should be
    diagnosed separately."""

    def test_eval_set_is_well_formed(self):
        seen_ids = set()
        for case in INTENT_EVAL_CASES:
            assert case["id"] not in seen_ids, "duplicate case id"
            seen_ids.add(case["id"])
            label = case["label"]
            assert label["classification"] in ("access_request", "not_access_request")
            if label["classification"] == "not_access_request":
                assert label["target_email"] is None and label["module"] is None
    def test_eval_set_covers_key_scenarios(self):
        ids = {c["id"] for c in INTENT_EVAL_CASES}
        required = {
            "clear_request", "missing_target_email", "missing_module",
            "ambiguous_access_request",
            "decoy_mentions_access_but_isnt_a_request",
        }
        assert required.issubset(ids), "eval set missing a required scenario category"


# --- Tier 3: end-to-end scenario replay ------------------------------------
#
# The supplied materials do not include the runtime SDK or an executable
# test environment, so this section defines the replay matrix and the
# exact assertions that would be wired into CI once those dependencies
# are available — not a placeholder for something left unfinished.
#
# Runs the complete handle_access_request() path with a fake provisioning/
# ticketing/CRM layer against a synthetic scenario matrix. The single most
# important invariant this tier checks that no lower tier can: every
# non-granted outcome results in ZERO calls to provisioning. Tier 1 tests
# the authorization functions in isolation and can't catch a wiring bug
# where, say, the provisioning call ends up before the authorization check
# in a future refactor. This tier would catch that wiring regression.

E2E_CASES = [
    {
        "id": "fresh_admin_grants_payroll",
        "account_status": "active",
        "admin_fresh": True,
        "target_email": "jane@acme.com",
        "raw_module": "payroll",
        "expected_outcome": "granted",
        "expect_provisioning_call": True,
    },
    {
        "id": "stale_admin_escalates",
        "account_status": "active",
        "admin_fresh": False,
        "target_email": "jane@acme.com",
        "raw_module": "payroll",
        "expected_outcome": "escalated",
        "expect_provisioning_call": False,
    },
    {
        "id": "suspended_account_escalates",
        "account_status": "suspended",
        "admin_fresh": True,
        "target_email": "jane@acme.com",
        "raw_module": "payroll",
        "expected_outcome": "escalated",
        "expect_provisioning_call": False,
    },
    {
        "id": "unknown_module_escalates",
        "account_status": "active",
        "admin_fresh": True,
        "target_email": "jane@acme.com",
        "raw_module": "some made-up module",
        "expected_outcome": "escalated",
        "expect_provisioning_call": False,
    },
    {
        "id": "duplicate_of_granted_request_reports_done_without_regranting",
        "account_status": "active",
        "admin_fresh": True,
        "target_email": "jane@acme.com",
        "raw_module": "payroll",
        "prior_claim_state": "granted",
        "expected_outcome": "granted",
        "expect_provisioning_call": False,  # already done — must not re-call
    },
    {
        "id": "provisioning_timeout_becomes_outcome_unknown",
        # Tests one of the strongest safety properties in the Part 2
        # design: a timeout is not proof of failure, so it must not be
        # silently reported as "granted" (risking the customer being told
        # something untrue) or auto-retried (risking a double-grant). It
        # becomes its own terminal state and escalates for reconciliation.
        #
        # Also the regression case for the claim_id-propagation fix: the
        # assertion below on claim_id continuity is what this case exists
        # to protect. Before that fix, the escalation's audit record would
        # have claim_id=None, disconnected from the pending record already
        # written for this claim — exactly what a reconciliation process
        # needs to NOT happen.
        "account_status": "active",
        "admin_fresh": True,
        "target_email": "jane@acme.com",
        "raw_module": "payroll",
        "provisioning_result": "timeout",
        "expected_outcome": "escalated",
        "expected_claim_state": "outcome_unknown",
        "expect_provisioning_call": True,
        "assert_claim_id_continuity": True,
        # A real run of this case would assert:
        #   pending_record.claim_id == outcome_unknown_record.claim_id
        #   == escalated_record.claim_id
        # i.e. all three audit records written for this one request carry
        # the same claim_id, so a reconciliation query on that ID finds
        # the full history instead of an orphaned escalation.
    },
    {
        "id": "intent_extraction_failure_escalates_without_provisioning",
        # Proves the strongest claim in this design end-to-end: "no LLM
        # anywhere in the authorization decision" includes the case where
        # the LLM call itself raises, not just where it returns a bad
        # answer. extract_intent()'s except Exception branch returns
        # classification="access_request" with both fields null, which
        # hits the "ambiguous_access_request" escalation before account
        # status, authorization, or the claim store are ever touched.
        "llm_call_raises": True,
        "expected_outcome": "escalated",
        "expected_reason": "ambiguous_access_request",
        "expect_provisioning_call": False,
    },
]

# NOTE: an earlier draft of this matrix included a
# "target_user_not_in_account_escalates" case, testing that the target of
# a grant must actually be a user on the account. That check is NOT
# present in the shipped access_control.py, so the case was removed here
# rather than left in place testing behavior the code doesn't have.
# It remains a reasonable candidate for a follow-up if the platform
# exposes an authoritative user-directory lookup — see the written
# response's disagreements section.


class FakeProvisioning:
    def __init__(self):
        self.calls = []

    def grant_module_access(self, account_id, target_email, module):
        self.calls.append((account_id, target_email, module))


class FakeTicketing:
    def __init__(self):
        self.queue_assignments = []
        self.notes = []
        self.replies = []

    def assign_to_queue(self, ticket_id, queue):
        self.queue_assignments.append((ticket_id, queue))

    def add_note(self, ticket_id, note):
        self.notes.append((ticket_id, note))

    def post_reply(self, ticket_id, body, close):
        self.replies.append((ticket_id, body, close))


class TestEndToEndScenarioReplay:
    """The real harness wires FakeProvisioning/FakeTicketing/a fresh
    _InMemoryAccessDecisionStore into access_control's module-level
    dependencies for the duration of each case, calls handle_access_request(ctx,
    customer), and asserts on the AccessDecision plus the fakes' recorded
    calls — not just the return value. Sketch below; wiring omitted since
    this file isn't executed, but the assertions are the actual test:

        for case in E2E_CASES:
            provisioning = FakeProvisioning()
            ticketing = FakeTicketing()
            # ... patch ac.provisioning, ac.ticketing, ac._store,
            #     and the CRM target-user lookup per case ...
            decision = ac.handle_access_request(ctx, customer)

            assert decision.outcome == case["expected_outcome"]
            assert (len(provisioning.calls) == 1) == case["expect_provisioning_call"]
            if not case["expect_provisioning_call"] and case["expected_outcome"] == "escalated":
                assert ticketing.queue_assignments, "escalation must route to tier2"
    """

    def test_e2e_case_matrix_is_well_formed(self):
        for case in E2E_CASES:
            assert case["expected_outcome"] in ("granted", "escalated")
            assert isinstance(case["expect_provisioning_call"], bool), case["id"]

            # A "granted" outcome with no prior claim implies exactly one
            # provisioning call — that's the only way a fresh grant happens.
            if case["expected_outcome"] == "granted" and not case.get("prior_claim_state"):
                assert case["expect_provisioning_call"] is True, case["id"]

            # A duplicate of an already-granted claim reports done WITHOUT
            # calling provisioning again — the idempotency guarantee.
            if case.get("prior_claim_state") == "granted":
                assert case["expect_provisioning_call"] is False, case["id"]

            # "Escalated" does NOT by itself imply no provisioning call was
            # made — a request can be authorized, reach provisioning, and
            # still escalate if the outcome comes back FAILED or
            # OUTCOME_UNKNOWN. Only escalations from validation/authorization
            # failures (caught before any claim is acquired) should have
            # expect_provisioning_call == False; the presence of
            # "provisioning_result" in a case is what signals the call was
            # actually attempted.
            if case["expected_outcome"] == "escalated" and "provisioning_result" not in case:
                assert case["expect_provisioning_call"] is False, case["id"]
            if "provisioning_result" in case:
                assert case["expect_provisioning_call"] is True, case["id"]

