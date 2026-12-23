"""Train, validation and test sets that share neither pipe sections nor defects.

The line is cut into blocks of consecutive sections.  Between two blocks lies a guard section that
belongs to no split.  A sample is used when everything it shows of the pipeline, apart from tiny
far-away parts, lies inside one block.
"""

import itertools
import random
from dataclasses import asdict, dataclass

from .dataset_common import SPLITS, DatasetError

MIN_SECTION_FRACTION = 0.002     # share of the picture from which on a section counts as shown
MIN_GUARD_M = 4.0                # a guard section must not be a short elbow


@dataclass
class Block:
    """Sections `first` to `last` (inclusive) of one pipeline."""

    index: int
    split: str
    first: int
    last: int
    s0: float
    s1: float

    def contains(self, section):
        """True when the section number belongs to the block."""
        return self.first <= section <= self.last

    def as_dict(self):
        """JSON form."""
        return asdict(self)


def default_block_count(length_m):
    """Number of blocks for a line: about 77 m each, or a single one for a short line."""
    return 13 if length_m >= 600.0 else (5 if length_m >= 250.0 else 1)


def cut_blocks(sections, count, guard=1):
    """Blocks of about equal length, `guard` sections apart; the split is still empty."""
    if count < 1 or guard < 0:
        raise DatasetError("the number of blocks must be positive and the guard not negative")
    number = len(sections)
    if number < count + guard * (count - 1):
        raise DatasetError(f"{number} sections are not enough for {count} blocks "
                           f"with {guard} guard section(s) between them")
    begin, total = sections[0]["s0"], sections[-1]["s1"] - sections[0]["s0"]
    starts = [0]
    ends = []
    for k in range(1, count):
        wanted = begin + total * k / count
        rest = (count - k) + guard * (count - k - 1)
        options = range(starts[-1] + 1, number - guard - rest + 1)
        def cost(first_guard):
            gap = sections[first_guard:first_guard + guard]
            width = gap[-1]["s1"] - gap[0]["s0"] if gap else MIN_GUARD_M
            middle = 0.5 * (gap[0]["s0"] + gap[-1]["s1"]) if gap else sections[first_guard]["s0"]
            return abs(middle - wanted) + (1000.0 if width < MIN_GUARD_M else 0.0)
        cut = min(options, key=cost)
        ends.append(cut - 1)
        starts.append(cut + guard)
    ends.append(number - 1)
    return [Block(i, "", a, b, sections[a]["s0"], sections[b]["s1"])
            for i, (a, b) in enumerate(zip(starts, ends))]


def assign_splits(blocks, ratios, contents, seed=0):
    """Give every block a split.

    `contents` holds one dictionary of numbers per block (for example length and defects per
    class).  The assignment whose shares of all these numbers are closest to `ratios` wins; ties
    are broken by the seed.
    """
    if len(ratios) != len(SPLITS) or min(ratios) < 0.0 or sum(ratios) <= 0.0:
        raise DatasetError("three non-negative ratios are needed (train, val, test)")
    ratios = [r / sum(ratios) for r in ratios]
    used = [i for i, r in enumerate(ratios) if r > 0.0]
    if len(blocks) < len(used):
        for block in blocks:
            block.split = SPLITS[used[0]]
        return blocks
    keys = sorted({key for content in contents for key in content})
    totals = {key: sum(content.get(key, 0.0) for content in contents) for key in keys}
    generator = random.Random(seed)
    if len(used) ** len(blocks) <= 60000:
        options = list(itertools.product(used, repeat=len(blocks)))
        generator.shuffle(options)
    else:
        options = ([generator.choices(used, [ratios[i] for i in used])[0] for _ in blocks]
                   for _ in range(60000))
    best, best_cost = None, float("inf")
    for option in options:
        if len(set(option)) < len(used):
            continue
        cost = 0.0
        for key in keys:
            if totals[key] <= 0.0:
                continue
            share = [0.0] * len(SPLITS)
            for i, content in zip(option, contents):
                share[i] += content.get(key, 0.0) / totals[key]
            cost += sum((share[i] - ratios[i]) ** 2 / max(ratios[i], 0.05) for i in used)
        if cost < best_cost - 1e-12:
            best, best_cost = tuple(option), cost
    for block, i in zip(blocks, best):
        block.split = SPLITS[i]
    return blocks


def make_blocks(sections, defects, count=None, ratios=(0.70, 0.15, 0.15), guard=1, seed=0):
    """Blocks with splits for a line; `defects` is a list of (section number, class)."""
    length = sections[-1]["s1"] - sections[0]["s0"]
    count = count or default_block_count(length)
    blocks = cut_blocks(sections, count, guard)
    contents = []
    for block in blocks:
        content = {"length": block.s1 - block.s0}
        for section, label in defects:
            if block.contains(section):
                content[label] = content.get(label, 0) + 1
        contents.append(content)
    return assign_splits(blocks, ratios, contents, seed)


def block_of(sections_shown, blocks):
    """The block that contains every given section number, or None."""
    for block in blocks:
        if sections_shown and all(block.contains(k) for k in sections_shown):
            return block
    return None


# ------------------------------------------------------------------------------------ samples
def shown_sections(metadata, min_fraction=MIN_SECTION_FRACTION):
    """Numbers of the sections a sample shows clearly enough to count for the split."""
    size = metadata["camera"]["width"] * metadata["camera"]["height"]
    return sorted({item["index"] for item in metadata["pipeline"]["sections"]
                   if item["pixels"] >= min_fraction * size})


def assign_samples(samples, blocks_by_scene, min_fraction=MIN_SECTION_FRACTION):
    """Distribute samples: {split: [ids]} and {id: reason} for the samples that cannot be used.

    A sample without a visible pipeline (hard negative) goes to the block it was planned for, or
    to the block next to the vehicle.
    """
    out, excluded = {name: [] for name in SPLITS}, {}
    for metadata in samples:
        sample = metadata["sample_id"]
        blocks = blocks_by_scene[metadata["scene"]["id"]]
        shown = shown_sections(metadata, min_fraction)
        foreign = {d["section"] for d in metadata["defects"]}
        if shown or foreign:
            block = block_of(sorted(set(shown) | foreign), blocks)
            if block is None:
                excluded[sample] = "shows sections " + ", ".join(
                    str(k) for k in sorted(set(shown) | foreign)) + ", which are not all in one block"
                continue
        else:
            s = metadata["pipeline"]["nearest_s_m"]
            block = next((b for b in blocks if b.s0 <= s <= b.s1), None)
            if block is None:
                excluded[sample] = "lies next to a guard section"
                continue
        out[block.split].append(sample)
    return {name: sorted(ids) for name, ids in out.items()}, excluded


def overlaps(assignment, samples, min_fraction=MIN_SECTION_FRACTION):
    """Messages about anything that two splits have in common; an empty list means no leakage."""
    by_id = {metadata["sample_id"]: metadata for metadata in samples}
    problems, owner = [], {}
    kinds = {"sample": {}, "pair": {}, "section": {}, "defect": {}, "defect asset": {}}
    for split, ids in assignment.items():
        if len(set(ids)) != len(ids):
            problems.append(f"{split} contains a sample twice")
        for sample in ids:
            if sample in owner and owner[sample] != split:
                problems.append(f"sample {sample} is in {owner[sample]} and in {split}")
            owner[sample] = split
            metadata = by_id.get(sample)
            if metadata is None:
                problems.append(f"{split} contains {sample}, which has no metadata")
                continue
            scene = metadata["scene"]["id"]
            kinds["pair"].setdefault(metadata["pair_id"], set()).add(split)
            for k in shown_sections(metadata, min_fraction):
                kinds["section"].setdefault(f"{scene} {k}", set()).add(split)
            for defect in metadata["defects"]:
                kinds["defect"].setdefault(f"{scene} {defect['id']}", set()).add(split)
                kinds["defect asset"].setdefault(defect["asset_id"], set()).add(split)
    for kind, table in kinds.items():
        for name, splits in sorted(table.items()):
            if len(splits) > 1:
                problems.append(f"{kind} {name} appears in {' and '.join(sorted(splits))}")
    return problems
