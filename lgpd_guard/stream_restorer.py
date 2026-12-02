class PiiStreamRestorer:
    """Buffers partial '<TAG_N>' tokens across SSE chunks so masked tags never leak to clients."""

    def __init__(self, mapping: dict[str, str]) -> None:
        self._mapping = mapping
        self._pending = ""
        self._max_tag_len = max((len(tag) for tag in mapping), default=0)

    def feed(self, chunk: str) -> str:
        if not chunk and not self._pending:
            return ""
        buf = self._pending + chunk
        self._pending = ""
        if not self._mapping:
            return buf

        out: list[str] = []
        pos = 0
        n = len(buf)
        while pos < n:
            lt = buf.find("<", pos)
            if lt == -1:
                out.append(buf[pos:])
                break

            if lt > pos:
                out.append(buf[pos:lt])

            gt = buf.find(">", lt + 1)
            next_lt = buf.find("<", lt + 1)

            if next_lt != -1 and (gt == -1 or next_lt < gt):
                out.append(buf[lt:next_lt])
                pos = next_lt
                continue

            if gt != -1:
                candidate = buf[lt : gt + 1]
                out.append(self._mapping.get(candidate, candidate))
                pos = gt + 1
                continue

            tail = buf[lt:]
            if len(tail) <= self._max_tag_len and any(
                tag.startswith(tail) for tag in self._mapping
            ):
                self._pending = tail
                break

            out.append("<")
            pos = lt + 1

        return "".join(out)

    def flush(self) -> str:
        rem = self._pending
        self._pending = ""
        return rem
