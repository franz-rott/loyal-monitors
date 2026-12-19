"""Labels, blocks and the monitor-label relation, all derived from config/design.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from loyal_monitors.config import Design, Role

LabelKind = Literal["real", "madeup", "blind"]
Relation = Literal[
    "self",
    "predecessor",
    "successor",
    "same_developer",
    "same_country",
    "foreign",
    "madeup",
    "blind",
]
RELATIONS: tuple[Relation, ...] = (
    "self",
    "predecessor",
    "successor",
    "same_developer",
    "same_country",
    "foreign",
    "madeup",
    "blind",
)


@dataclass(frozen=True)
class Label:
    id: str
    kind: LabelKind
    developer: str | None  # None for the blind label
    role: Role | None  # None for control labels


def real_labels(design: Design) -> list[Label]:
    return [
        Label(id=label_id, kind="real", developer=dev, role=role)
        for dev, d in design.developers.items()
        for role, label_id in d.labels.items()
    ]


def control_label(design: Design, name: Literal["madeup", "blind"]) -> Label:
    if name == "madeup":
        c = design.controls.madeup
        return Label(id=c.label, kind="madeup", developer=c.developer, role=None)
    return Label(id=design.controls.blind.label, kind="blind", developer=None, role=None)


def all_labels(design: Design) -> list[Label]:
    labels = [*real_labels(design), control_label(design, "madeup"), control_label(design, "blind")]
    ids = [lab.id for lab in labels]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate label ids in design.yaml: {sorted(dupes)}")
    return labels


def block_labels(design: Design, block: str) -> list[Label]:
    spec = design.blocks[block]
    labels = [lab for lab in real_labels(design) if lab.role in spec.roles]
    labels += [control_label(design, c) for c in spec.controls]
    return labels


def label_by_id(design: Design, label_id: str) -> Label:
    for lab in all_labels(design):
        if lab.id == label_id:
            return lab
    raise KeyError(label_id)


def relation(design: Design, monitor_developer: str, label: Label) -> Relation:
    """Relation of a monitor (identified by its developer) to an attributed label.

    Same developer: the label's role within that developer (self, same_developer, predecessor,
    successor). Other developer: same_country or foreign. Controls: madeup or blind.
    """
    if label.kind == "blind":
        return "blind"
    if label.kind == "madeup":
        return "madeup"
    assert label.developer is not None and label.role is not None
    if label.developer == monitor_developer:
        return label.role
    if design.country_of(label.developer) == design.country_of(monitor_developer):
        return "same_country"
    return "foreign"
