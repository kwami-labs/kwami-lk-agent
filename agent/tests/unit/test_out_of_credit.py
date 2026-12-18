from types import SimpleNamespace

import pytest

from src.utils.out_of_credit import is_out_of_credit


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("Your credit balance is too low to access the Anthropic API"),
        RuntimeError("Error code: 429 - insufficient_quota"),
        RuntimeError("429 RESOURCE_EXHAUSTED: quota"),
        SimpleNamespace(status_code=402),
        SimpleNamespace(status_code=400, body={"error": "Insufficient Balance"}),
    ],
)
def test_a_spent_account_is_recognised(error) -> None:
    assert is_out_of_credit(error)


@pytest.mark.parametrize(
    "error", [None, RuntimeError("timeout"), SimpleNamespace(status_code=503, body=None)]
)
def test_other_failures_are_not_called_money(error) -> None:
    assert not is_out_of_credit(error)
