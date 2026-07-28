import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel
from sqlalchemy.orm import Session

from onyx.connectors.capability_checks.models import (
    CapabilityCheck,
    CapabilityCheckContext,
    CapabilityCheckResult,
    CapabilityCheckStatus,
    CapabilityCheckTrigger,
    CredentialCapabilityReport,
    compute_capability_verdicts,
)
from onyx.connectors.capability_checks.registry import (
    get_applicable_capabilities,
    get_capability_checks,
)
from onyx.connectors.exceptions import (
    ConnectorValidationError,
    UnexpectedValidationError,
)
from onyx.connectors.factory import identify_connector_class, instantiate_connector
from onyx.connectors.interfaces import BaseConnector
from onyx.connectors.models import InputType
from onyx.db.models import Credential
from onyx.utils.logger import setup_logger
from onyx.utils.threadpool_concurrency import run_with_timeout

logger = setup_logger()

# Default per-check hang guard. Deliberately long: checks run async with no
# total budget, and a slow probe is vastly cheaper than a failed indexing run.
# Its sole purpose is to stop a stuck probe from blocking a worker thread
# forever. Known-slow probes override it via
# ``CapabilityCheck.timeout_seconds``.
CAPABILITY_CHECK_TIMEOUT_SECONDS = 60

_SKIP_NEEDS_INSTANCE_MESSAGE = (
    "Requires a connector instance -- will re-run automatically when the "
    "connector is instantiated."
)
_SKIP_NEEDS_CONFIG_MESSAGE = (
    "Requires connector configuration -- will re-run automatically when the "
    "connector is configured."
)
_TIMEOUT_MESSAGE = (
    "Check timed out; the source may be slow -- try re-running the checks."
)


class _CheckOutcome(BaseModel):
    """
    Outcome of one check execution, before it is joined with the check's
    metadata into a result row. Shared across checks with one run callable.
    """

    status: CapabilityCheckStatus
    message: str = ""
    error_type: str | None = None
    duration_ms: int | None = None


def _build_result(
    check: CapabilityCheck, outcome: _CheckOutcome
) -> CapabilityCheckResult:
    return CapabilityCheckResult(
        capability=check.capability,
        check_id=check.check_id,
        display_name=check.display_name,
        required=check.required,
        status=outcome.status,
        message=outcome.message,
        error_type=outcome.error_type,
        is_fallback=check.is_fallback,
        remediation=check.remediation,
        docs_link=check.docs_link,
        duration_ms=outcome.duration_ms,
    )


def _execute_check(
    check: CapabilityCheck, context: CapabilityCheckContext
) -> _CheckOutcome:
    """
    Executes one check under its hang guard and maps the outcome to a status.

    A timeout maps to INDETERMINATE, never FAILED: a slow source is not proof of
    a broken credential.
    """
    timeout_seconds = check.timeout_seconds or CAPABILITY_CHECK_TIMEOUT_SECONDS
    start = time.monotonic()

    def elapsed_ms() -> int:
        return int((time.monotonic() - start) * 1000)

    try:
        run_with_timeout(timeout_seconds, check.run, context)
    except ConnectorValidationError as e:
        return _CheckOutcome(
            status=CapabilityCheckStatus.FAILED,
            message=str(e),
            error_type=type(e).__name__,
            duration_ms=elapsed_ms(),
        )
    except TimeoutError as e:
        return _CheckOutcome(
            status=CapabilityCheckStatus.INDETERMINATE,
            message=_TIMEOUT_MESSAGE,
            error_type=type(e).__name__,
            duration_ms=elapsed_ms(),
        )
    except UnexpectedValidationError as e:
        return _CheckOutcome(
            status=CapabilityCheckStatus.INDETERMINATE,
            message=str(e),
            error_type=type(e).__name__,
            duration_ms=elapsed_ms(),
        )
    except Exception as e:
        logger.warning(
            "Capability check %s raised an unexpected error: %s",
            check.check_id,
            e,
        )
        return _CheckOutcome(
            status=CapabilityCheckStatus.INDETERMINATE,
            message=str(e),
            error_type=type(e).__name__,
            duration_ms=elapsed_ms(),
        )
    return _CheckOutcome(status=CapabilityCheckStatus.PASSED, duration_ms=elapsed_ms())


def run_capability_checks(
    checks: Sequence[CapabilityCheck],
    context: CapabilityCheckContext,
) -> list[CapabilityCheckResult]:
    """Runs checks sequentially and maps their outcomes to statuses.

    Sequential on purpose: source APIs can rate limit aggressively, so
    concurrent probes against the same credential are counterproductive. Check
    failures become result rows; this function never raises for them.

    Checks sharing one run callable (the perm-sync fallback registered under
    both sync capabilities) execute once; the outcome mirrors onto each result.
    """
    results: list[CapabilityCheckResult] = []
    outcome_by_run_callable: dict[
        Callable[[CapabilityCheckContext], None], _CheckOutcome
    ] = {}
    for check in checks:
        if (
            check.requires_connector_config
            and context.connector_specific_config is None
        ):
            results.append(
                _build_result(
                    check,
                    _CheckOutcome(
                        status=CapabilityCheckStatus.SKIPPED,
                        message=_SKIP_NEEDS_CONFIG_MESSAGE,
                    ),
                )
            )
            continue
        if check.requires_connector_instance and context.connector is None:
            results.append(
                _build_result(
                    check,
                    _CheckOutcome(
                        status=CapabilityCheckStatus.SKIPPED,
                        message=_SKIP_NEEDS_INSTANCE_MESSAGE,
                    ),
                )
            )
            continue

        if check.run not in outcome_by_run_callable:
            outcome_by_run_callable[check.run] = _execute_check(check, context)
        results.append(_build_result(check, outcome_by_run_callable[check.run]))
    return results


def generate_capability_report(
    db_session: Session,
    credential: Credential,
    connector_specific_config: dict[str, Any] | None = None,
    connector_id: int | None = None,
    input_type: InputType | None = None,
    trigger: CapabilityCheckTrigger = CapabilityCheckTrigger.MANUAL,
) -> CredentialCapabilityReport:
    """Runs every capability check for a credential and packages a report.

    Check failures are report content; this raises only for programmer errors
    (e.g. a source with no connector class). Without a
    ``connector_specific_config``, instantiation falls back to the source's
    ``minimal_probe_config()``; when that is None or instantiation fails,
    instance-requiring checks are SKIPPED. Unlike ``validate_ccpair_for_user``,
    no source is exempted: MOCK_CONNECTOR must run so integration tests can
    exercise the full pipeline.
    """
    source = credential.source
    checks = get_capability_checks(source)
    connector_class = identify_connector_class(source, input_type)

    instantiation_config = (
        connector_specific_config
        if connector_specific_config is not None
        else connector_class.minimal_probe_config()
    )
    connector: BaseConnector | None = None
    if instantiation_config is not None:
        try:
            connector = instantiate_connector(
                db_session=db_session,
                source=source,
                input_type=input_type,
                connector_specific_config=instantiation_config,
                credential=credential,
            )
        except Exception as e:
            logger.warning(
                "Could not instantiate %s connector for capability checks; "
                "instance-requiring checks will be skipped: %s",
                source,
                e,
            )

    credential_json = (
        credential.credential_json.get_value(apply_mask=False)
        if credential.credential_json
        else {}
    )
    context = CapabilityCheckContext(
        source=source,
        credential_json=credential_json,
        connector=connector,
        # The real config only, never the probe config: checks marked
        # requires_connector_config must skip on config-less runs.
        connector_specific_config=connector_specific_config,
    )
    results = run_capability_checks(checks, context)
    return CredentialCapabilityReport(
        credential_id=credential.id,
        source=source,
        connector_id=connector_id,
        checked_at=datetime.now(timezone.utc),
        trigger=trigger,
        verdicts=compute_capability_verdicts(
            get_applicable_capabilities(source), results
        ),
        check_results=results,
    )
