def run(ctx):
    trace = {
        "ticket_id": ctx.ticket_id,
        "steps": [],
        "started": time.time(),
    }

    customer = crm.fetch_customer_record(ctx.account_id)

    # Deterministic safety boundary for ALL autonomous actions.
    status = str(customer.get("status", "")).lower()

    if status in ("suspended", "delinquent"):
        return escalate(
            ctx,
            trace,
            reason=f"account_status_{status}",
        )

    # Dedicated path for access requests.
    # The general LLM loop never gets to decide whether it can perform
    # provisioning.
    access_decision = handle_access_request(
        ctx,
        customer,
    )

    if access_decision.outcome != "not_access_request":
        trace["outcome"] = (
            f"access:"
            f"{access_decision.outcome}:"
            f"{access_decision.reason}"
        )
        trace["duration"] = (
            time.time() - trace["started"]
        )

        log.info(
            json.dumps(trace)
        )

        return {
            "ticket_id": ctx.ticket_id,
            "outcome": trace["outcome"],
        }

    # Existing general-purpose read/reply path continues below.
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": (
                f"Ticket: {ctx.subject}\n\n"
                f"{ctx.body}"
            ),
        },
    ]

    ...

