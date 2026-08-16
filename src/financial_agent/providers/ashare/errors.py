"""A 股 Provider 错误类型。"""

from __future__ import annotations


class ProviderError(Exception):
    """Provider 基类错误。"""

    code: str = "provider_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class EntityNotFoundError(ProviderError):
    code = "entity_not_found"


class ProviderUnavailableError(ProviderError):
    code = "provider_unavailable"


class DisclosureEmptyError(ProviderError):
    code = "disclosure_empty"


class ParseFailedError(ProviderError):
    code = "parse_failed"
