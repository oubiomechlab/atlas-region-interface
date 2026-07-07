from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RegionTarget:
    """One reconstruction target defined by one or more integer label IDs."""

    name: str
    labels: tuple[int, ...]
    label_names: tuple[str, ...] = ()
    primary_label: int | None = None

    def __post_init__(self) -> None:
        labels = tuple(int(label) for label in self.labels)
        if not labels:
            raise ValueError("RegionTarget requires at least one label")
        object.__setattr__(self, "labels", labels)
        if self.label_names:
            if len(self.label_names) != len(labels):
                raise ValueError("label_names length must match labels length")
            object.__setattr__(self, "label_names", tuple(str(name) for name in self.label_names))
        else:
            object.__setattr__(self, "label_names", tuple(str(label) for label in labels))
        primary = int(self.primary_label) if self.primary_label is not None else labels[0]
        if primary not in labels:
            raise ValueError("primary_label must be included in labels")
        object.__setattr__(self, "primary_label", primary)

    @property
    def label_merge(self) -> tuple[tuple[int, int], ...]:
        """Remap non-primary labels into the primary label for target-mask reconstruction."""
        return tuple((label, int(self.primary_label)) for label in self.labels if label != int(self.primary_label))
