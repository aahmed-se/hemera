"""Transactional prefix page tables. Only live slots keep pages reachable."""
from array import array
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class History:
    ids: tuple[int, ...] = ()
    pages: tuple[int, ...] = ()
    base: int = 0


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    count: int
    pages: tuple[int, ...]
    readonly: bool = False
    base: int = 0


class PagePlan:
    """Stage unique rows in dependency order. No published metadata is mutated."""

    def __init__(self, live, batch, block, capacity, sharing, window=0, *, all_rows=False):
        if all_rows and sharing:
            raise ValueError("Verification requires unshared query rows")
        self.all_rows = all_rows
        self.window = window
        # Equal suffixes from different absolute positions or ancestors
        # must never alias. Explicit forks still share their stored pages.
        if window and any(entry.base for entry in live.values()):
            sharing = False
        self.live = dict(live)
        self.block = block
        self.capacity = capacity
        self.spans: list[Span] = []
        self.tokens = array("Q")
        self.last: list[int] = []
        self.copies = []
        self.reused = 0
        refs = Counter(p for entry in live.values() for p in entry.pages)
        available = (p for p in range(capacity) if p not in refs)
        index = {}
        contents = {}
        for entry in live.values():
            parent = -1
            for j, p in enumerate(entry.pages):
                part = entry.ids[j*block:(j+1)*block]
                if len(part) > len(contents.get(p, ())):
                    contents[p] = part
                    index[parent, part] = p
                parent = p

        # A page key includes its parent, which identifies the entire preceding
        # token sequence. An identical block at a different prefix cannot hit.
        endings = {}
        for slot, new in batch:
            before = live.get(slot, History())
            ids = before.ids + tuple(new)
            start = len(before.ids)
            first = start // block
            pages = list(before.pages[:first])
            parent = pages[-1] if pages else -1
            missing = False
            for offset in range(first*block, len(ids), block):
                part = ids[offset:offset+block]
                prev = before.pages[first] if offset < start and first < len(before.pages) else None
                page = index.get((parent, part)) if sharing and not missing else None
                if page is not None:
                    start = offset + len(part)
                else:
                    missing = True
                    if prev is not None and len(contents[prev]) == len(before.ids) - offset:
                        # Extending the unused end is safe. A sibling writing
                        # different IDs later must detach its visible prefix.
                        page = prev
                    else:
                        page = next(available, None)
                        if page is None:
                            raise BufferError("Insufficient free KV pages for this batch")
                        if prev is not None:
                            self.copies.append((prev*block, page*block, len(before.ids)-offset))
                    contents[page] = part
                    index[parent, part] = page
                pages.append(page)
                parent = page
            drop = max(0, len(ids) - window + 1) // block if window else 0
            self.live[slot] = History(ids[drop * block :], tuple(pages[drop:]), before.base + drop * block)
            end = (parent, len(ids))
            self.reused += start - len(before.ids)
            if start == len(ids) and end in endings:
                self.last.append(endings[end])
                continue
            # A previous tick may have computed the whole prompt. Replay only
            # its last query for the logits, preserving the committed KV row.
            readonly = start == len(ids)
            if readonly:
                start -= 1
                self.reused -= 1
            self.tokens.extend(ids[start:])
            self.spans.append(Span(start, len(ids) - start, tuple(pages), readonly, before.base))
            endings[end] = len(self.spans)-1
            self.last.append(endings[end])
        self.refs = Counter(p for entry in self.live.values() for p in entry.pages)

    @property
    def output_rows(self):
        return len(self.tokens) if self.all_rows else len(self.spans)

    def requests(self):
        out = array("Q", [len(self.spans)])
        for span in self.spans:
            out.extend((span.start, span.count, int(span.readonly)))
            out.extend(span.pages[: (span.start + span.count + self.block - 1) // self.block])
        return out

    def split(self, entries):
        """Bound mask construction before materializing per-query history indices.

        Short prompts stay batched. A long prefill runs in causal order and the
        next tile reads the rows committed by the previous tile on the device.
        """
        n = len(self.tokens)
        if n * (n + sum(span.start for span in self.spans)) <= entries:
            yield self, True
            return
        offset = 0
        for span in self.spans:
            pos = span.start
            stop = pos + span.count
            if stop > entries:
                raise ValueError("One attention row exceeds the device limit")
            while pos < stop:
                count = min(stop-pos, entries//stop)
                tile = PagePlan({}, [], self.block, self.capacity, False, self.window, all_rows=self.all_rows)
                tile.spans = [Span(pos, count, span.pages, span.readonly, span.base)]
                tile.tokens = self.tokens[offset:offset+count]
                if not offset:
                    tile.copies = self.copies
                offset += count
                pos += count
                yield tile, self.all_rows or pos == stop

    def indices(self, *, compact=False):
        """Map each query to visible rows, gathering a shared history only once."""
        if compact:
            # A single causal span is fully described by its page table.
            # Do not construct one growing tuple of ancestors per token.
            (span,) = self.spans
            stop = span.start + span.count
            positions = list(range(span.start, stop))
            writes = [
                self.capacity * self.block if span.readonly
                else span.pages[pos // self.block] * self.block + pos % self.block
                for pos in positions
            ]
            pages = span.pages[:(stop + self.block - 1) // self.block]
            if span.base:
                positions = [span.base + p for p in positions]
            return positions, writes, [span.count - 1], pages, None
        old = {}
        pending = {}
        positions, writes, ends, visible = [], [], [], []
        for span in self.spans:
            for pos in range(span.start, span.start+span.count):
                physical = span.pages[pos//self.block]*self.block + pos%self.block
                positions.append(span.base + pos)
                writes.append(self.capacity*self.block if span.readonly else physical)
                if not span.readonly:
                    pending[physical] = len(writes)-1
            ends.append(len(writes)-1)
        for span in self.spans:
            prefix = []
            for pos in range(span.start + span.count):
                address = span.pages[pos//self.block]*self.block + pos%self.block
                if pos >= span.start and span.readonly:
                    prefix.append(-1-len(visible))
                elif address in pending:
                    prefix.append(-1-pending[address])
                else:
                    prefix.append(old.setdefault(address, len(old)))
                if pos >= span.start:
                    visible.append(tuple(prefix[-self.window :]) if self.window else tuple(prefix))
        return positions, writes, ends, list(old), visible
