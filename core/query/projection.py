"""Fuzzy projection operator."""

from __future__ import annotations

from typing import Any


class Projection:
    """Project selected fuzzy attributes from tuple results."""

    def project(self, data: list[dict], attributes: list[str]) -> list[dict]:
        if not attributes:
            return data

        projected: list[dict] = []
        for row in data:
            projected.append({attr: row.get(attr) for attr in attributes})
        return projected
