"""Compare lgpd-guard with other tools on public datasets written by other people.

    pip install -e ".[bench]"
    python -m spacy download pt_core_news_lg
    python -m evals.benchmark_external            # downloads ~50 MB, takes ~10 minutes

Rules: tune only on the datasets' train splits; run this once per release; publish the result
whatever it is. An entity counts as hidden only if every letter and digit of it is masked, by
any label. All datasets are synthetic, so the numbers do not predict results on real text.
"""

from collections import Counter
from collections.abc import Callable, Iterator
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import sys
import time
import urllib.request

from lgpd_guard import BrPiiProtector, is_valid_cnpj, is_valid_cpf

Span = tuple[int, int]
Doc = tuple[str, list[tuple[int, int, str]]]
Tool = Callable[[str], list[Span]]

CACHE = Path.home() / ".cache" / "lgpd-guard-bench"
HF = "https://huggingface.co/datasets"
FILES = {
    "filter": (
        f"{HF}/lucianfialho/privacy-filter-br-dataset/resolve/"
        "6c35d39ebf518fe59a273d410f372bdd63ac179e/holdout.jsonl",
        "127ebb7c8ab69a650d12583de42ecb15c771e23453c55a5d9681eecd18f452db",
    ),
    "pii_br": (
        f"{HF}/ai-safety-brazil/pii-br-synthetic/resolve/"
        "abf7a55b5caf00e3f6295cf448bb3cd5396bb1cc/data/test.parquet",
        "ac0b108b1c37e61b0a97e6f257632533c257aaeeaaa635968a767bbcb972a518",
    ),
    "legal": (
        f"{HF}/celiudos/corpus-synthetic-lgpd/resolve/"
        "4249f407bb160d24f9a8f9dde8e06c2274880f03/data/train-00000-of-00001.parquet",
        "bdeb4871cc8ec32866250d6205f0333df4559a7fb04c9815ff31c86ac3876c6b",
    ),
    "nym": (
        f"{HF}/Wismut/nym-pii-multilingual-data/resolve/"
        "abe23bf08c305f5824b1643dc4f079f06ccb2ad1/validation.jsonl",
        "2970f8eabdfc1a956cd0001e931fb1427476ae1819b2978d7aebf2475bb24d4e",
    ),
}


def _file(name: str) -> Path:
    url, sha = FILES[name]
    path = CACHE / f"{name}{Path(url).suffix}"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    if sha and hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise RuntimeError(f"unexpected content in {path}")
    return path


def _jsonl(name: str) -> list[dict]:
    return [json.loads(line) for line in _file(name).open(encoding="utf-8")]


def _parquet(name: str) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(_file(name)).to_pylist()


def load_filter(start: int, stop: int) -> Iterator[Doc]:
    """Documents rewritten by an LLM. Labels are incomplete: use recall, not precision."""
    kinds = {
        "private_person": "PERSON", "private_phone": "PHONE", "private_email": "EMAIL",
        "private_cpf": "CPF", "private_cnpj": "CNPJ", "private_address": "ADDRESS",
        "private_date": "DATE", "private_rg": "RG", "private_pis": "PIS", "private_cnh": "CNH",
    }
    rows = _jsonl("filter")
    random.Random(20261129).shuffle(rows)
    for row in rows[start:stop]:
        gold = []
        for ent in row["entities"]:
            value = row["text"][ent["start"] : ent["end"]]
            kind = kinds.get(ent["label"])
            if not kind or "*" in value:  # already masked in the source
                continue
            if kind == "ADDRESS" and not re.search("[A-Za-z]", value):
                kind = "CEP"
            if (kind == "CPF" and not is_valid_cpf(value)) or (
                kind == "CNPJ" and not is_valid_cnpj(value)
            ):
                kind += " (invalid)"
            gold.append((ent["start"], ent["end"], kind))
        yield row["text"], gold


def load_pii_br() -> Iterator[Doc]:
    """Half of the texts have no PII. Phones (00000) and e-mails (.invalid) are artifacts."""
    for row in _parquet("pii_br"):
        yield row["text"], [(s["start"], s["end"], s["label"]) for s in row["spans"]]


_TITLE = re.compile(r"(?:(?:Sra?|Dra?|Senhora?)\b\.?\s*)+", re.IGNORECASE)


def load_legal() -> Iterator[Doc]:
    """Long legal documents; only names are scored. Inspected while tuning: not a blind test."""
    for row in _parquet("legal"):
        text, pos, names, current = row["conteudo"], 0, [], None
        for token, tag in zip(row["tokens"], row["ner_tags"]):
            at = text.find(token, pos)
            if at < 0:
                names = None
                break
            pos = at + len(token)
            if tag == 1:
                current = [at, pos]
                names.append(current)
            elif tag == 2 and current:
                current[1] = pos
            else:
                current = None
        if names is not None:
            gold = []
            for a, b in names:
                # "Sr." and "Dra." identify nobody; tools differ on whether they mask them
                title = _TITLE.match(text, a, b)
                if title is None or title.end() < b:
                    gold.append((title.end() if title else a, b, "PERSON"))
            yield text, gold


_PT = re.compile(r"[çã]o\b|ções\b|\bnão\b|\bum[a]?\b|\bpel[oa]\b|\bd[oa]s\b", re.IGNORECASE)
_NOT_PT = re.compile(r"\b(?:el|los|las|und|the|del|della|les|ción|și|av|het)\b|ción\b", re.IGNORECASE)


def load_nym() -> Iterator[Doc]:
    """Portuguese rows of a multilingual set, 20% with typos. Language is inferred."""
    kinds = {
        "GIVEN_NAME": "PERSON", "SURNAME": "PERSON", "EMAIL": "EMAIL", "PHONE": "PHONE",
        "PHONE_NUMBER": "PHONE", "DATE_OF_BIRTH": "BIRTH", "STREET_ADDRESS": "ADDRESS",
    }
    for row in _jsonl("nym"):
        text = row["text"]
        if len(set(m.lower() for m in _PT.findall(text))) < 3 or _NOT_PT.search(text):
            continue
        yield text, [
            (e["start"], e["end"], kinds[e["label"]]) for e in row["entities"] if e["label"] in kinds
        ]


def lgpd_guard_tool(protector: BrPiiProtector) -> Tool:
    tag = re.compile(r"<[A-Z_]+_\d+>")

    def find(text: str) -> list[Span]:
        (masked,), mapping, _ = protector.mask_texts([text])
        literals, values, last = [], [], 0
        for match in tag.finditer(masked):
            if match.group() in mapping:
                literals.append(masked[last : match.start()])
                values.append(mapping[match.group()])
                last = match.end()
        tail = masked[last:]
        if "".join(a + b for a, b in zip(literals, values)) + tail != text:
            # The same value appeared in two formats: locate it by the text around it
            regex = "".join(re.escape(lit) + "(.+?)" for lit in literals) + re.escape(tail)
            found = re.fullmatch(regex, text, re.DOTALL)
            assert found is not None
            return [found.span(i + 1) for i in range(len(values))]
        spans, pos = [], 0
        for literal, value in zip(literals, values):
            pos += len(literal)
            spans.append((pos, pos + len(value)))
            pos += len(value)
        return spans

    return find


def presidio_tool(brazil: bool) -> Tool:
    """Presidio with the large Portuguese model, optionally plus CPF, CNPJ and CEP rules."""
    from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_analyzer.predefined_recognizers import PhoneRecognizer

    class Checked(PatternRecognizer):
        def __init__(self, entity: str, regex: str, check: Callable[[str], bool], word: str):
            self._check = check
            super().__init__(
                supported_entity=entity, patterns=[Pattern(word, regex, 0.5)], context=[word],
                supported_language="pt",
            )

        def validate_result(self, pattern_text: str) -> bool:
            return self._check(pattern_text)

    nlp = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "pt", "model_name": "pt_core_news_lg"}],
        }
    ).create_engine()
    registry = RecognizerRegistry(supported_languages=["pt"])
    registry.load_predefined_recognizers(languages=["pt"], nlp_engine=nlp)
    if brazil:
        dash = r"[-‐-―−]"
        registry.remove_recognizer("PhoneRecognizer")
        registry.add_recognizer(
            PhoneRecognizer(supported_language="pt", supported_regions=("BR",))
        )
        registry.add_recognizer(Checked(
            "BR_CPF", rf"\b\d{{3}}[. ]?\d{{3}}[. ]?\d{{3}}(?:{dash}| )?\d{{2}}\b", is_valid_cpf, "cpf"
        ))
        registry.add_recognizer(Checked(
            "BR_CNPJ",
            rf"\b[A-Z\d]{{2}}[. ]?[A-Z\d]{{3}}[. ]?[A-Z\d]{{3}}[/ ]?[A-Z\d]{{4}}(?:{dash}| )?\d{{2}}\b",
            is_valid_cnpj, "cnpj",
        ))
        registry.add_recognizer(PatternRecognizer(
            supported_entity="BR_CEP", patterns=[Pattern("cep", r"\b\d{5}-\d{3}\b", 0.5)],
            supported_language="pt",
        ))
    engine = AnalyzerEngine(registry=registry, nlp_engine=nlp, supported_languages=["pt"])
    relevant = {
        "PERSON", "LOCATION", "DATE_TIME", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD",
        "IBAN_CODE", "IP_ADDRESS", "BR_CPF", "BR_CNPJ", "BR_CEP",
    }
    entities = [e for e in engine.get_supported_entities("pt") if e in relevant]
    return lambda text: [
        (r.start, r.end) for r in engine.analyze(text=text, language="pt", entities=entities)
    ]


def tarja_tool() -> Tool:
    import tarja

    return lambda text: [(m.start, m.end) for m in tarja.find(text)]


def score(docs: list[Doc], tool: Tool) -> dict[str, object]:
    hit: Counter[str] = Counter()
    total: Counter[str] = Counter()
    latencies: list[float] = []
    clean = with_pii = without_pii = false_alarms = 0
    tool(docs[0][0])
    for text, gold in docs:
        started = time.perf_counter()
        spans = tool(text)
        latencies.append((time.perf_counter() - started) * 1000)
        covered = bytearray(len(text))
        for a, b in spans:
            covered[a:b] = b"\1" * (b - a)
        all_hidden = True
        for a, b, kind in gold:
            hidden = all(covered[i] for i in range(a, b) if text[i].isalnum())
            total[kind] += 1
            hit[kind] += hidden
            all_hidden &= hidden
        if gold:
            with_pii += 1
            clean += all_hidden
        else:
            without_pii += 1
            false_alarms += bool(spans)
    return {
        "hidden_pct": {k: round(100 * hit[k] / total[k], 1) for k in sorted(total)},
        "counts": dict(sorted(total.items())),
        "docs_without_leak_pct": round(100 * clean / with_pii, 1),
        "false_alarm_pct": round(100 * false_alarms / without_pii, 1) if without_pii > 50 else None,
        "median_ms": round(statistics.median(latencies), 2),
    }


def main() -> None:
    from lgpd_guard.spacy_names import SpacyNameDetector

    sys.stdout.reconfigure(encoding="utf-8")
    # Holdout rows 0-8000 guided fixes; do not reuse them. 8000-10000 was first measured for
    # v0.2.0: a later release needs rows 10000+. The other three sets also guided fixes.
    datasets = {
        "privacy-filter-br (holdout 8000-10000)": list(load_filter(8000, 10000)),
        "pii-br-synthetic (test)": list(load_pii_br()),
        "corpus-synthetic-lgpd": list(load_legal()),
        "nym-pii (portuguese, validation)": list(load_nym()),
    }
    tools = {
        "lgpd-guard light": lgpd_guard_tool(BrPiiProtector(enable_ner=True)),
        "lgpd-guard spacy": lgpd_guard_tool(
            BrPiiProtector(enable_ner=True, name_detector=SpacyNameDetector())
        ),
        "lgpd-guard strict": lgpd_guard_tool(
            BrPiiProtector(enable_ner=True, name_detector=SpacyNameDetector(strict=True))
        ),
        "tarja": tarja_tool(),
        "presidio pt": presidio_tool(brazil=False),
        "presidio pt + BR": presidio_tool(brazil=True),
    }
    results: dict[str, dict[str, object]] = {}
    for dataset, docs in datasets.items():
        print(f"\n## {dataset}: {len(docs)} docs", flush=True)
        results[dataset] = {}
        for name, tool in tools.items():
            results[dataset][name] = row = score(docs, tool)
            print(name, json.dumps(row, ensure_ascii=False), flush=True)
    out = Path(__file__).with_name("benchmark_results.json")
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
