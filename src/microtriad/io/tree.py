"""Newick tree reader for phylogenetic diversity (Felsenstein's Newick format, as used by
QIIME 2 and FastTree). Quoted labels, bracketed comments and internal labels are accepted;
underscores are kept as written so tip names match feature IDs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from microtriad.errors import DataError

_PUNCTUATION = set("(),:;")


@dataclass(frozen=True)
class Tree:
    names: tuple[str | None, ...]
    parent: np.ndarray
    length: np.ndarray

    @property
    def n_nodes(self) -> int:
        return len(self.names)

    @property
    def root(self) -> int:
        return self.n_nodes - 1

    def children(self) -> list[list[int]]:
        out: list[list[int]] = [[] for _ in range(self.n_nodes)]
        for node, up in enumerate(self.parent.tolist()):
            if up >= 0:
                out[up].append(node)
        return out

    def tip_indices(self) -> np.ndarray:
        has_child = np.zeros(self.n_nodes, dtype=bool)
        has_child[self.parent[self.parent >= 0]] = True
        return np.flatnonzero(~has_child)

    def tip_names(self) -> list[str]:
        return [str(self.names[i]) for i in self.tip_indices()]

    def tip_index(self) -> dict[str, int]:
        return {str(self.names[i]): int(i) for i in self.tip_indices()}

    def root_distance(self) -> np.ndarray:
        lengths = np.nan_to_num(self.length, nan=0.0)
        lengths[self.root] = 0.0
        out = np.zeros(self.n_nodes)
        for node in range(self.n_nodes - 2, -1, -1):
            out[node] = out[self.parent[node]] + lengths[node]
        return out


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch == "[":
            end = text.find("]", i)
            if end < 0:
                raise DataError("E007", "unclosed comment '[' in the Newick tree")
            i = end + 1
        elif ch in _PUNCTUATION:
            out.append(ch)
            i += 1
        elif ch == "'":
            j, label = i + 1, []
            while True:
                if j >= n:
                    raise DataError("E007", "unclosed quoted label in the Newick tree")
                if text[j] == "'":
                    if j + 1 < n and text[j + 1] == "'":
                        label.append("'")
                        j += 2
                        continue
                    break
                label.append(text[j])
                j += 1
            out.append("\x00" + "".join(label))
            i = j + 1
        else:
            j = i
            while (
                j < n
                and text[j] not in _PUNCTUATION
                and text[j] not in "['"
                and not text[j].isspace()
            ):
                j += 1
            out.append("\x00" + text[i:j])
            i = j
    return out


def _postorder(parent: list[int]) -> list[int]:
    kids: list[list[int]] = [[] for _ in parent]
    for node, up in enumerate(parent):
        if up >= 0:
            kids[up].append(node)
    order: list[int] = []
    stack: list[tuple[int, bool]] = [(0, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
            continue
        stack.append((node, True))
        stack.extend((child, False) for child in reversed(kids[node]))
    return order


def parse_newick(text: str) -> Tree:
    tokens = _tokens(text)
    if not tokens:
        raise DataError("E007", "the Newick tree is empty")
    parent: list[int] = [-1]
    names: list[str | None] = [None]
    lengths: list[float] = [float("nan")]
    has_children = [False]
    cur, done, i = 0, False, 0
    while i < len(tokens):
        tok = tokens[i]
        if done:
            raise DataError("E007", "text after ';' in the Newick tree")
        if tok == "(":
            if names[cur] is not None or has_children[cur]:
                raise DataError("E007", "misplaced '(' in the Newick tree")
            has_children[cur] = True
            parent.append(cur)
            names.append(None)
            lengths.append(float("nan"))
            has_children.append(False)
            cur = len(parent) - 1
        elif tok == ",":
            if parent[cur] < 0:
                raise DataError("E007", "misplaced ',' in the Newick tree")
            parent.append(parent[cur])
            names.append(None)
            lengths.append(float("nan"))
            has_children.append(False)
            cur = len(parent) - 1
        elif tok == ")":
            if parent[cur] < 0:
                raise DataError("E007", "unbalanced ')' in the Newick tree")
            cur = parent[cur]
        elif tok == ":":
            if i + 1 >= len(tokens) or not tokens[i + 1].startswith("\x00"):
                raise DataError("E007", "':' without a branch length in the Newick tree")
            raw = tokens[i + 1][1:]
            try:
                lengths[cur] = float(raw)
            except ValueError as exc:
                raise DataError(
                    "E007", f"invalid branch length in the Newick tree: {raw!r}"
                ) from exc
            i += 1
        elif tok == ";":
            if cur != 0:
                raise DataError("E007", "unbalanced parentheses in the Newick tree")
            done = True
        else:
            if names[cur] is not None:
                raise DataError("E007", f"two labels for one node in the Newick tree: {tok[1:]!r}")
            names[cur] = tok[1:]
        i += 1
    if cur != 0:
        raise DataError("E007", "unbalanced parentheses in the Newick tree")
    order = _postorder(parent)
    new_index = {old: new for new, old in enumerate(order)}
    tree = Tree(
        names=tuple(names[old] for old in order),
        parent=np.array([new_index[parent[old]] if parent[old] >= 0 else -1 for old in order]),
        length=np.array([lengths[old] for old in order], dtype=float),
    )
    tips = tree.tip_indices()
    tip_names = [tree.names[t] for t in tips]
    if any(name is None or name == "" for name in tip_names):
        raise DataError("E007", "every tip of the Newick tree needs a name")
    if len(set(tip_names)) < len(tip_names):
        dup = sorted({str(x) for x in tip_names if tip_names.count(x) > 1})
        raise DataError("E001", f"duplicate tip names in the tree: {dup[:5]}")
    non_root = tree.length[:-1]
    if np.isnan(non_root).any():
        raise DataError(
            "E007",
            f"{int(np.isnan(non_root).sum())} branches of the tree have no length",
            "give a tree with branch lengths on every branch (for example from FastTree or "
            "IQ-TREE).",
        )
    if (non_root < 0).any():
        raise DataError(
            "E002",
            f"{int((non_root < 0).sum())} branches of the tree have a negative length",
            "set negative branch lengths to zero before running.",
        )
    return tree


def read_newick(path: str | Path) -> Tree:
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise DataError("E007", f"cannot read the tree file {p}: {exc}") from exc
    return parse_newick(text)
