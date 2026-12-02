"""Optional statistical name detector (pip install "lgpd-guard[spacy]" plus a Portuguese model)."""

from collections.abc import Iterator
import re
import threading

_MAX_CHUNK = 4000
_MAX_LINES = 400
_LINE = re.compile(r"[^\n]{1,%d}" % _MAX_CHUNK)
_BLOCK = re.compile(r"[\s\S]{1,%d}(?=\n|\Z)|[\s\S]{1,%d}" % (_MAX_CHUNK, _MAX_CHUNK))
_TAG = re.compile(r"<[A-Z_]+_\d+>")
_PARTICLE_BEFORE = re.compile(r"(?<!\w)d[ao]s? $")
_WORD = re.compile(r"[^\W\d_][\w'’.-]*")
# Field labels and business words that Portuguese models often tag as people
_NOT_NAMES = frozenset(
    "cpf cnpj rg cnh pis pasep cep pix id nf nfe cliente titular nome endereço endereco telefone "
    "email e-mail contato data valor total status pedido protocolo empresa fornecedor banco loja "
    "conta agência agencia responsável responsavel departamento setor equipe obrigado obrigada "
    "olá ola prezado prezada atenciosamente senhor senhora sr sra dr dra lgpd ltda".split()
)


class SpacyNameDetector:
    """Finds person names with a spaCy model. Safe to call from several threads."""

    def __init__(self, model: str = "pt_core_news_lg", *, strict: bool = False) -> None:
        """``strict`` also masks places: the models tag many surnames (Dias, Luz) as places."""
        self._strict = strict
        self._kinds = {"PER": "PERSON", "LOC": "LOCATION"} if strict else {"PER": "PERSON"}
        try:
            import spacy

            self._nlp = spacy.load(
                model, exclude=["tagger", "morphologizer", "parser", "lemmatizer", "attribute_ruler"]
            )
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                f"spaCy model {model!r} is not installed: "
                f"pip install spacy && python -m spacy download {model}"
            ) from exc
        self._lock = threading.Lock()

    def __call__(self, text: str) -> list[tuple[int, int, str]]:
        # One line at a time: names do not cross lines, and headings would confuse the model.
        # Thousands of tiny lines would be slow, so those go in larger blocks.
        unit = _BLOCK if text.count("\n") > _MAX_LINES else _LINE
        lines = [(m.start(), m.group(0)) for m in unit.finditer(text)]
        lines = [(offset, line) for offset, line in lines if _WORD.search(line)]
        spans: list[tuple[int, int, str]] = []
        with self._lock:
            for (offset, line), doc in zip(
                lines, self._nlp.pipe((line for _, line in lines), batch_size=64)
            ):
                for ent in doc.ents:
                    kind = self._kinds.get(ent.label_)
                    if kind:
                        for start, end in _clean(
                            line, ent.start_char, ent.end_char, keep_lone_caps=self._strict
                        ):
                            spans.append((offset + start, offset + end, kind))
        return spans


def _clean(
    line: str, start: int, end: int, *, keep_lone_caps: bool
) -> Iterator[tuple[int, int]]:
    """Drop tags, labels and punctuation the model glued to the name."""
    pieces: list[tuple[int, int]] = []
    pos = start
    for tag in _TAG.finditer(line):
        if tag.end() <= start or tag.start() >= end:
            continue
        if tag.start() > pos:
            pieces.append((pos, tag.start()))
        pos = tag.end()
    pieces.append((pos, end))

    for p_start, p_end in pieces:
        words = list(_WORD.finditer(line, p_start, p_end))
        while words and words[0].group(0).lower().strip(".'’-") in _NOT_NAMES:
            words.pop(0)
        while words and words[-1].group(0).lower().strip(".'’-") in _NOT_NAMES:
            words.pop()
        # A lone upper-case word is far more often a heading than a name.
        if not keep_lone_caps and len(words) == 1 and words[0].group(0).isupper():
            continue
        if any(w.group(0)[0].isupper() for w in words):
            last = words[-1]
            # The models leave out the leading particle of "da Luz"
            particle = _PARTICLE_BEFORE.search(line, max(0, words[0].start() - 5), words[0].start())
            yield particle.start() if particle else words[0].start(), last.start() + len(last.group(0).rstrip(".'’-"))
