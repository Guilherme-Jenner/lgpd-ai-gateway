import time

import pytest

from app.domain.models import ChatMessage
from app.infrastructure.pii.br_protector import BrPiiProtector
from lgpd_guard import is_valid_cnpj


def test_masks_and_restores_valid_br_pii():
    protector = BrPiiProtector()
    messages = [
        ChatMessage(
            role="user",
            content=(
                "CPF 52998224725, CNPJ 11.222.333/0001-81, "
                "email ana@empresa.com.br, tel (27) 99999-1234, CEP 29010-120"
            ),
        ),
        ChatMessage(
            role="user",
            content="Pix chave 123e4567-e89b-12d3-a456-426614174000 e CPF 111.444.777-35",
        ),
    ]

    masked, mapping, detections = protector.mask_messages(messages)

    assert "52998224725" not in masked[0].content
    assert "11.222.333/0001-81" not in masked[0].content
    assert "ana@empresa.com.br" not in masked[0].content
    assert "(27) 99999-1234" not in masked[0].content
    assert "29010-120" not in masked[0].content
    assert "123e4567-e89b-12d3-a456-426614174000" not in masked[1].content
    assert "111.444.777-35" not in masked[1].content

    assert "<CPF_1>" in masked[0].content
    assert "<CPF_2>" in masked[1].content
    assert "<PIX_EVP_1>" in masked[1].content
    assert set(detections) == {"CPF", "CNPJ", "EMAIL", "PHONE", "CEP", "PIX_EVP"}

    assert protector.restore(masked[0].content, mapping) == messages[0].content
    assert protector.restore(masked[1].content, mapping) == messages[1].content


def test_reuses_same_tag_for_repeated_pii_in_same_request():
    protector = BrPiiProtector()
    msg = ChatMessage(
        role="user",
        content="Titular CPF 529.982.247-25 confirmou o CPF 52998224725.",
    )
    masked, mapping, _ = protector.mask_messages([msg])

    assert masked[0].content == "Titular CPF <CPF_1> confirmou o CPF <CPF_1>."
    assert list(mapping.keys()) == ["<CPF_1>"]


def test_avoids_false_positives_on_invalid_numbers_and_trace_ids():
    protector = BrPiiProtector()
    text = (
        "Protocolo 12345678900, repetido 111.111.111-11, "
        "valor R$ 1.234,56 e trace_id 123e4567-e89b-12d3-a456-426614174000"
    )

    masked, mapping, detections = protector.mask_messages([ChatMessage(role="user", content=text)])

    assert masked[0].content == text
    assert mapping == {}
    assert detections == []


def test_masks_valid_luhn_card_and_ignores_invalid_digits():
    protector = BrPiiProtector()
    text = "Cartao valido 4532 0151 1283 0366 e codigo 1234567890123456"

    masked, mapping, detections = protector.mask_messages([ChatMessage(role="user", content=text)])

    assert "4532 0151 1283 0366" not in masked[0].content
    assert "<CARD_1>" in masked[0].content
    assert "1234567890123456" in masked[0].content
    assert detections == ["CARD"]
    assert protector.restore(masked[0].content, mapping) == text


def test_br_protector_latency_under_15ms():
    protector = BrPiiProtector()
    msg = ChatMessage(
        role="user",
        content=(
            "Cliente CPF 529.982.247-25 comprou R$ 1.234,56 via Pix "
            "chave 123e4567-e89b-12d3-a456-426614174000, tel (27) 99999-1234."
        ),
    )

    start = time.perf_counter()
    protector.mask_messages([msg])
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert elapsed_ms < 15.0


def _mask(text: str) -> str:
    return BrPiiProtector(enable_ner=True).mask_texts([text])[0][0]


def test_alphanumeric_cnpj_check_digits():
    # Official Receita Federal / Serpro worked example
    assert is_valid_cnpj("12.ABC.345/01DE-35")
    assert is_valid_cnpj("12ABC34501DE35")
    assert not is_valid_cnpj("12.ABC.345/01DE-36")
    assert not is_valid_cnpj("12.ABC.345/01DE-3A")


@pytest.mark.parametrize(
    "text, masked",
    [
        ("CNPJ 12.ABC.345/01DE-35.", "CNPJ <CNPJ_1>."),
        ("cnpj 12.abc.345/01de-35", "cnpj <CNPJ_1>"),
        ("CNPJ 12ABC34501DE35", "CNPJ <CNPJ_1>"),
        ("lote 12ABC34501DE36", "lote 12ABC34501DE36"),
        ("cpf 529 982 247 25", "cpf <CPF_1>"),
        ("CPF 529.982.247\u201325", "CPF <CPF_1>"),
        ("Meu nome é João Pereira", "Meu nome é <PERSON_1>"),
        ("Oi, meu nome é joão pereira e quero cancelar", "Oi, meu nome é <PERSON_1> e quero cancelar"),
        ("Me chamo Ana, tudo bem?", "Me chamo <PERSON_1>, tudo bem?"),
        ("CLIENTE: JOÃO DA SILVA", "CLIENTE: <PERSON_1>"),
        ("Cliente: João", "Cliente: <PERSON_1>"),
        ("CLIENTE: CPF 529.982.247-25", "CLIENTE: CPF <CPF_1>"),
        ("O cliente pediu reembolso", "O cliente pediu reembolso"),
        ("pedido 1199887766", "pedido 1199887766"),
        ("protocolo 2026112700", "protocolo 2026112700"),
        ("pedido n. 11987654321", "pedido n. 11987654321"),
        ("11987654321", "<PHONE_1>"),
        ("tel 11 9 8765-4321", "tel <PHONE_1>"),
        ("telefone 1132456789", "telefone <PHONE_1>"),
        ("+55 (11) 98765-4321", "<PHONE_1>"),
        ("(27) 99876-5432", "<PHONE_1>"),
        ("CNPJ 50 620 587 0001 00", "CNPJ <CNPJ_1>"),
        ("CPF 529\u202f982\u202f247\u202f25", "CPF <CPF_1>"),
        ("CPF 529.982.247-26", "CPF <CPF_1>"),
        ("protocolo 529.982.247-26", "protocolo 529.982.247-26"),
        ("RG nº 12.345.678-9, SSP", "RG nº <RG_1>, SSP"),
        ("modelo 12.345.678-9", "modelo 12.345.678-9"),
        ("| PIS/PASEP | 97751123695 |", "| PIS/PASEP | <PIS_1> |"),
        ("PIS sob o nº 46884186561", "PIS sob o nº <PIS_1>"),
        ("**CNH:** 62426141260", "**CNH:** <CNH_1>"),
        ("Título de Eleitor: 641546542380", "Título de Eleitor: <VOTER_ID_1>"),
        ("nascido em 22/01/1995", "nascido em <BIRTH_DATE_1>"),
        ("Nascimento: 5 de maio de 1990", "Nascimento: <BIRTH_DATE_1>"),
        ("data de nascimento 1937-03-12", "data de nascimento <BIRTH_DATE_1>"),
        ("vencimento 22/01/2027", "vencimento 22/01/2027"),
        ("Agência: 0001-9, conta corrente 12.345-6", "Agência: <BANK_1>, conta corrente <BANK_2>"),
        ("a conta de R$ 1500", "a conta de R$ 1500"),
        ("CEP 01310100", "CEP <CEP_1>"),
        ("item 01310100", "item 01310100"),
        ("Telefone: 99955-6203", "Telefone: <PHONE_1>"),
        ("período 2020-2026", "período 2020-2026"),
        ("**Nome:** Esther Sarah Almeida", "**Nome:** <PERSON_1>"),
        ("| Nome | Ana Lima |", "| Nome | <PERSON_1> |"),
        ("De: Ana Lima", "De: <PERSON_1>"),
        ("Para: Departamento de Recursos Humanos", "Para: Departamento de Recursos Humanos"),
        ("moro na rua das flores, 120", "moro na <ADDRESS_1>"),
        ("a rua estava cheia, com 3 carros", "a rua estava cheia, com 3 carros"),
        ("Rua A, 978, Capão do Pequi, Várzea Grande/MT — CEP 78134-004",
         "<ADDRESS_1> — CEP <CEP_1>"),
        ("lote 20000000000014", "lote 20000000000014"),
        ("NOME_DO_TITULAR: Ana Lima", "NOME_DO_TITULAR: <PERSON_1>"),
        ("Olá Vitória! Tudo bem?", "Olá <PERSON_1>! Tudo bem?"),
        ("Olá Equipe, tudo bem?", "Olá Equipe, tudo bem?"),
        ("cliente maria da silva pediu reembolso", "cliente <PERSON_1> pediu reembolso"),
        ("nome: carlos eduardo", "nome: <PERSON_1>"),
        ("olá maria, tudo bem?", "olá <PERSON_1>, tudo bem?"),
        ("olá tudo bem?", "olá tudo bem?"),
        ("O cliente novo pediu reembolso", "O cliente novo pediu reembolso"),
        ("O Nome do titular não foi informado", "O Nome do titular não foi informado"),
        ("Responsável informado: Ana Lima | Protocolo", "Responsável informado: <PERSON_1> | Protocolo"),
        ("Responsável informado: não consta", "Responsável informado: não consta"),
        ("Maria da Silva quer cancelar o plano.", "<PERSON_1> quer cancelar o plano."),
        ("LARA GIOVANA DA CUNHA, CPF 529.982.247-25", "<PERSON_1>, CPF <CPF_1>"),
        ("Isis Sabrina Araújo é colaboradora da empresa", "<PERSON_1> é colaboradora da empresa"),
        ("[14:32] Laís Raquel Rodrigues: Olá", "[14:32] <PERSON_1>: Olá"),
        ("Banco do Brasil e Termos de Uso", "Banco do Brasil e Termos de Uso"),
        ("CNS 700001925786303", "CNS <CNS_1>"),
        ("CID-10: F32.1 e CID-11 5A11", "CID-10: <CID_1> e CID-11 <CID_2>"),
        ("paciente com HIV e diabetes", "paciente com <HEALTH_1>"),
        ("tratamento de quimioterapia", "tratamento de <HEALTH_1>"),
    ],
)
def test_detection_boundaries(text: str, masked: str):
    assert _mask(text) == masked


def test_email_is_masked_without_trailing_punctuation():
    assert _mask("Envie para ana.b+c@empresa.com.br.") == "Envie para <EMAIL_1>."


@pytest.mark.parametrize(
    "unit",
    ["a.", "a@", "a.b@", "1", "1 ", "11 ", "1.", "A", "Aa ", "A1", "Rua ", "Rua A, ", "Rua A n ",
     "cliente: ", "Cliente Aa ", "CLIENTE: AA ", "meu nome é ", "meu nome é a ", "me chamo aa da ",
     "(11) ", "+55 ", "9 ", "<", "<CPF_", " ", "\u202f", "Nome: ", "**Nome:** ", "| Nome | ", "De: A", "nasc ", "RG nº ",
     "conta ", "rua a ", "rua a, 1, A", "Atenciosamente\n", "Responsável aa ", "1.1", "ABC1",  "\n", "-", "pix "],
)
@pytest.mark.parametrize("prefix", ["", "Rua A,", "Cliente Aa", "meu nome é", "a@"])
def test_masking_time_is_bounded_on_hostile_input(prefix: str, unit: str):
    text = (prefix + unit * 32000)[:32000]
    start = time.perf_counter()
    BrPiiProtector(enable_ner=True).mask_texts([text])
    assert time.perf_counter() - start < 1.0


def test_name_found_once_is_masked_everywhere_in_the_request():
    masked, mapping, _ = BrPiiProtector(enable_ner=True).mask_texts(
        ["Cliente: Ana Souza", "a ANA SOUZA ligou; Ana Sousa não"]
    )
    assert masked[1] == "a <PERSON_1> ligou; Ana Sousa não"
    assert mapping == {"<PERSON_1>": "Ana Souza"}


def test_name_detector_spans_never_break_tags_and_errors_propagate():
    def detector(text: str):
        start = text.index("Ana")
        return [(0, 8, "PERSON"), (start, start + 3, "PERSON"), (start, start + 3, "PERSON")]

    protector = BrPiiProtector(name_detector=detector)
    masked, _, _ = protector.mask_texts(["<CPF_1> x Ana"])
    assert masked == ["<CPF_1> x <PERSON_1>"]

    def broken(_text: str):
        raise RuntimeError("model crashed")

    with pytest.raises(RuntimeError):
        BrPiiProtector(name_detector=broken).mask_texts(["oi"])


def test_gateway_refuses_to_start_without_the_configured_name_model(monkeypatch):
    from app.api.dependencies import build_pii_protector
    from app.infrastructure.config import load_settings

    monkeypatch.setenv("NER_MODE", "spacy")
    monkeypatch.setenv("SPACY_MODEL", "modelo_inexistente")
    with pytest.raises(RuntimeError):
        build_pii_protector(load_settings())
    monkeypatch.setenv("NER_MODE", "outro")
    with pytest.raises(ValueError):
        load_settings()


def test_spacy_detector_finds_names_without_context():
    pytest.importorskip("spacy")
    from lgpd_guard.spacy_names import SpacyNameDetector

    try:
        detector = SpacyNameDetector()
    except RuntimeError:
        pytest.skip("pt_core_news_lg not installed")
    protector = BrPiiProtector(enable_ner=True, name_detector=detector)
    text = "Maria da Silva quer cancelar o plano. CPF 529.982.247-25"
    masked, mapping, _ = protector.mask_texts([text])
    assert masked == ["<PERSON_1> quer cancelar o plano. CPF <CPF_1>"]
    assert protector.restore(masked[0], mapping) == text


def test_detected_places_do_not_break_addresses():
    def detector(text: str):
        return [(m, m + 6, "LOCATION") for m in [text.find("Flores")] if m >= 0]

    masked, _, _ = BrPiiProtector(enable_ner=True, name_detector=detector).mask_texts(
        ["moro na Rua das Flores, 120, em Flores"]
    )
    assert masked == ["moro na <ADDRESS_1>, em <LOCATION_1>"]


def test_strict_mode_masks_surnames_tagged_as_places():
    pytest.importorskip("spacy")
    from lgpd_guard.spacy_names import SpacyNameDetector

    try:
        detector = SpacyNameDetector(strict=True)
    except RuntimeError:
        pytest.skip("pt_core_news_lg not installed")
    protector = BrPiiProtector(enable_ner=True, name_detector=detector)
    text = "O proprietário de imóvel Ibor Gonçalves solicitou o reparo em Curitiba."
    masked, mapping, _ = protector.mask_texts([text])
    assert "Gonçalves" not in masked[0] and "Curitiba" not in masked[0]
    assert protector.restore(masked[0], mapping) == text
