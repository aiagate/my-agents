"""Result type: explicit success/failure values instead of control-flow exceptions."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AppError:
    code: str
    message: str
    detail: str = ""

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


@dataclass(frozen=True, slots=True)
class Ok[T]:
    value: T

    def is_ok(self) -> bool:
        return True

    def is_err(self) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class Err[E]:
    error: E

    def is_ok(self) -> bool:
        return False

    def is_err(self) -> bool:
        return True


type Result[T, E] = Ok[T] | Err[E]


def unwrap_or[T, E](result: Result[T, E], default: T) -> T:
    return result.value if isinstance(result, Ok) else default
