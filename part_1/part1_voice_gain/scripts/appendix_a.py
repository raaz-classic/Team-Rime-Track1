"""Shared validation helpers for Appendix A selection and bootstrap scripts."""

from __future__ import annotations

import hashlib
import re

ID_PATTERN = re.compile(r"[A-Za-z0-9._-]+\Z")


def validate_local_id(value: str, field_name: str = "item_id") -> str:
    if not value or not ID_PATTERN.fullmatch(value):
        raise ValueError(
            f"Invalid {field_name} {value!r}: use only ASCII letters, digits, '.', '_' or '-'."
        )
    return value


def validate_pooled_id(value: str) -> str:
    parts = value.split("/")
    if len(parts) != 2:
        raise ValueError(
            f"Invalid pooled ID {value!r}: expected '<team_id>/<item_id>'."
        )
    validate_local_id(parts[0], "team_id")
    validate_local_id(parts[1], "item_id")
    return value


def canonical_pooled_id(local_id: str, team_id: str | None) -> str:
    if "/" in local_id:
        pooled_id = validate_pooled_id(local_id)
        id_team = pooled_id.split("/", 1)[0]
        if team_id and team_id != id_team:
            raise ValueError(
                f"ID {local_id!r} conflicts with its team_id value {team_id!r}."
            )
        return pooled_id

    validate_local_id(local_id)
    if not team_id:
        raise ValueError(
            f"Candidate {local_id!r} has no team_id; pooled candidates must use "
            "'team_id/item_id' IDs."
        )
    validate_local_id(team_id, "team_id")
    return f"{team_id}/{local_id}"


def sha256_uint(payload: str) -> int:
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest(), "big")
