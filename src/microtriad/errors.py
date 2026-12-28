from __future__ import annotations

from dataclasses import dataclass


class MicroTriadError(Exception):
    exit_code = 3

    def __init__(self, code: str, message: str, hint: str | None = None) -> None:
        self.code = code
        self.message = message
        self.hint = hint
        text = f"{code}: {message}"
        if hint:
            text += f"\nHow to fix: {hint}"
        super().__init__(text)


class DataError(MicroTriadError, ValueError):
    exit_code = 1


class ConfigError(MicroTriadError, ValueError):
    exit_code = 2


@dataclass(frozen=True)
class Notice:
    code: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"
