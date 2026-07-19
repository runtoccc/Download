from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from ..record_models import SearchTerm, SourceRecord
from ..utils import WarningLogger


class DiscoverySourceTimeoutError(TimeoutError):
    def __init__(self, message: str, *, partial_records: Sequence[SourceRecord] | None = None) -> None:
        super().__init__(message)
        self.partial_records = list(partial_records or [])


class DiscoverySource(ABC):
    name: str

    @abstractmethod
    def discover_species(
        self,
        species_name: str,
        search_terms: Sequence[SearchTerm],
        warning_logger: WarningLogger,
    ) -> list[SourceRecord]:
        raise NotImplementedError
