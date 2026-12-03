import re

from .patterns import DASH, SP

# Light contextual NER. Every quantifier is bounded so hostile input stays linear.
_UP = "A-ZÀ-ÖØ-Þ"
_LOW = "a-zß-öø-ÿ"
_END = rf"(?![{_UP}{_LOW}])"
_TITLE_WORD = rf"[{_UP}][{_LOW}]{{1,30}}(?:['’-][{_UP}][{_LOW}]{{1,30}})?{_END}"
_PARTICLE = r"(?:d[aeo]s?|e)"
# First words that show a field value is not a person ("Responsável: Equipe de ...")
_NOT_NAME = (
    r"(?!(?i:CPF|CNPJ|RG|CNH|PIS|CEP|PIX|CNS|ID|NF|TEL|EMAIL|n[aã]o|departamento|diretoria|setor|"
    r"equipe|empresa|loja|financeiro|recursos|ger[eê]ncia|coordena[cç][aã]o|banco|minist[eé]rio|"
    r"secretaria|prefeitura|central|suporte|atendimento|fornecedor|cliente|consultoria|"
    r"distribuidora|com[eé]rcio|ind[uú]stria|cooperativa|associa[cç][aã]o|data|valor|total|"
    r"raz[aã]o|denomina[cç][aã]o|nome|dados|matr[ií]cula|registro|endere[cç]o|telefone|edital|"
    r"intima[cç][aã]o|notifica[cç][aã]o|arquivo|perfil|relat[oó]rio|contrato|termo|recibo|"
    r"comprovante|cadastro|ficha|prontu[aá]rio|resumo|hist[oó]rico|sistema|bot|assistente)\b)"
)
_TITLE = rf"{_NOT_NAME}{_TITLE_WORD}"
_CAPS = rf"{_NOT_NAME}[{_UP}]{{2,30}}{_END}(?![-\d])"
_CAPS_PARTICLE = r"(?:D[AEO]S?|E)"
_GAP = rf"(?:{SP}{{1,3}}|{SP}?\r?\n{SP}?)"

# Words that end a lowercase name or self-introduction ("meu nome é joão e quero cancelar")
_STOP = (
    r"(?!(?:d[aeo]s?|e|eu|que|quero|queria|preciso|gostaria|com|sou|moro|estou|tenho|meu|minha|seu|sua|"
    r"cpf|cnpj|rg|cnh|pis|cep|pix|telefone|email|para|por|mas|aqui|na|no|nas|nos|em|o|a|os|as|"
    r"um|uma|uns|umas|não|nao|sobre|entre|sem|até|ate|após|apos|antes|depois|quando|onde|como|"
    r"porque|pois|já|ja|ainda|também|tambem|só|so|muito|mais|menos|sim|ok|bom|boa|tudo|bem|"
    r"dia|tarde|noite|olá|ola|prezado|prezada|pessoal|equipe|galera|gente|todos|todas|amigos|"
    r"pediu|solicitou|informou|enviou|disse|falou|mandou|ligou|escreveu|cancelou|pagou|recebeu|"
    r"comprou|fez|tem|esta|está|foi|vai|pode|deve|quer|precisa|aguarda|reclamou|abriu|assinou|"
    r"aprovou|confirmou|autorizou|novo|nova|antigo|antiga|ativo|ativa|inativo|inativa|vip|"
    r"premium|final|atual|principal|geral|padrão|padrao|especial|corporativo|corporativa|"
    r"empresarial|físico|fisico|física|fisica|jurídico|juridico|jurídica|juridica|satisfeito|"
    r"satisfeita|insatisfeito|insatisfeita|inadimplente|cadastrado|cadastrada|registrado|"
    r"registrada|oculto|oculta|anônimo|anonimo|anônima|anonima|reembolso|cancelamento|suporte|"
    r"atendimento|cadastro|contrato|sistema|serviço|servico|produto|plano|pedido|pagamento|"
    r"fatura|boleto|nota|conta|completo|social|civil|fantasia|m[aã]e|pai|usu[aá]ri[oa]|"
    r"consumidor(?:a)?|cliente|paciente|titular|funcion[aá]ri[oa]|colaborador(?:a)?|"
    r"contratad[oa]|benefici[aá]ri[oa]|favorecid[oa]|pagador(?:a)?|correntista|solicitante|"
    r"segurad[oa]|destinat[aá]ri[oa]|remetente|comprador(?:a)?|vendedor(?:a)?|respons[aá]vel|"
    r"logradouro|bairro|munic[ií]pio|cidade|estado|uf|endere[cç]o|descri[cç][aã]o|c[oó]digo|"
    r"quantidade|unidade|itens|item|forma|meio|tipo)\b)"
)


def _name(word: str, particle: str, extra: str) -> str:
    return rf"{word}(?:{_GAP}(?:{particle}{_GAP})?{word}){extra}"


def _any_case(minimum: int) -> str:
    extra = f"{{{minimum},4}}"
    return (
        rf"(?:{_name(_TITLE, _PARTICLE, extra)}|{_name(_CAPS, _CAPS_PARTICLE, extra)})"
    )


_ROLE = (
    r"cliente|paciente|titular|funcion[aá]ri[oa]|colaborador(?:a|\(a\))?|contratad[oa](?:\(a\))?|"
    r"benefici[aá]ri[oa]|favorecid[oa]|pagador(?:a)?|correntista|solicitante|segurad[oa]|"
    r"destinat[aá]ri[oa]|remetente|comprador(?:a)?|vendedor(?:a)?|respons[aá]vel"
)
# Field separator, also in Markdown, tables, and JSON: "Nome: ", "**Nome:** ", "| Nome | ", '"cliente": "'
_FIELD_SEP = rf"[\"'*_]{{0,3}}{SP}{{0,2}}[:|=][\"'*_|\s]{{0,6}}"
_EMPHASIS = r"[*_]{0,3}"

_LOWER_WORD = rf"{_NOT_NAME}{_STOP}[{_LOW}]{{2,30}}{_END}"

# "cliente Maria da Silva" / "cliente maria da silva pediu": Title Case or lowercase >= 2 words.
_WEAK = re.compile(
    rf"\b(?i:{_ROLE}|sr\(?a?\)?\.?(?:\(a\))?|sra\.?|dra?\.?|nome|assinado por|aprovado por|"
    rf"emitido por|nascimento de|prezad[oa](?:\(a\))?):?{_GAP}{_EMPHASIS}"
    rf"({_name(_TITLE, _PARTICLE, '{1,4}')}|{_name(_LOWER_WORD, 'd[aeo]s?', '{1,3}')})"
)
_ROLE_QUAL = (
    r"(?:d[aeo]s?|pel[oa]s?|final|atual|principal|legal|t[eé]cnic[oa]|financeir[oa]|comercial|"
    r"titular|cadastrad[oa]|informad[oa]|indicad[oa]|identificad[oa]|conta|contrato|plano|projeto|"
    r"setor|empresa)"
)
# "Cliente: João" / "nome: carlos eduardo" / "**NOME COMPLETO:** JOÃO PEREIRA"
_FIELD = re.compile(
    rf"\b(?i:nome(?:(?:{SP}|_)(?:completo|d[oa](?:{SP}|_)\w{{1,20}}))?|(?:{_ROLE})(?:{SP}{_ROLE_QUAL}){{0,2}})"
    rf"{_FIELD_SEP}({_any_case(0)}|{_name(_LOWER_WORD, 'd[aeo]s?', '{1,3}')})"
)
# "De: Ana Souza": could be a department, so at least two words.
_HEADER = re.compile(
    rf"\b(?:(?:De|Para|DE|PARA){_FIELD_SEP}|(?i:att|atenciosamente)[.,:]?[*_\s]{{0,8}})"
    rf"({_any_case(1)})"
)
# Self-introduction, any casing. Over-masking is harmless here: it is restored later.
_INTRO = re.compile(
    rf"\b(?i:meu nome (?:completo )?[eé]|me chamo|chamo-me):?{_GAP}"
    rf"({_any_case(0)}|{_name(_LOWER_WORD, 'd[aeo]s?', '{0,2}')})"
)
# "Olá Ana," / "olá maria," / "Prezada Ana Lima": greetings name the reader.
_GREETING = re.compile(
    rf"\b(?i:ol[aá]|oi|prezad[oa]|car[oa]),?{SP}{_EMPHASIS}"
    rf"({_name(_TITLE, _PARTICLE, '{0,3}')}|{_name(_LOWER_WORD, 'd[aeo]s?', '{0,2}')})"
    r"(?=\s{0,2}[,!.:;\n]|\s{0,2}$)"
)
# Standalone Title Case names with a Portuguese particle ("Maria da Silva quer cancelar"),
# excluding common institutional, document, calendar and geographic phrases.
_NOT_PARTICLE_NOUN = (
    r"(?!(?i:dia|fim|termo|termos|pol[ií]tica|nota|folha|ordem|lista|plano|cart[aã]o|imposto|"
    r"certid[aã]o|comprovante|relat[oó]rio|manual|c[oó]digo|lei|decreto|portaria|resolu[cç][aã]o|"
    r"contrato|acordo|festa|feriado|semana|m[eê]s|ano|centro|portal|sistema|servi[cç]o|grupo|"
    r"rede|casa|instituto|funda[cç][aã]o|universidade|faculdade|col[eé]gio|escola|hospital|"
    r"cl[ií]nica|tribunal|c[aâ]mara|conselho|estado|munic[ií]pio|governo|brasil|rio|janeiro|"
    r"fevereiro|mar[cç]o|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro|"
    r"segunda|ter[cç]a|quarta|quinta|sexta|s[aá]bado|domingo|sa[uú]de|educa[cç][aã]o|fazenda|"
    r"justi[cç]a|trabalho|privacidade|uso|cr[eé]dito|d[eé]bito|renda|resid[eê]ncia|espera|"
    r"pagamento|rodap[eé]|m[aã]es|pais|crian[cç]as|norte|sul|leste|oeste|paulo|gerais|grosso|"
    r"santo|t[ií]tulo|eleitor|identidade|habilita[cç][aã]o|carteira|passaporte|procura[cç][aã]o|"
    r"estatuto|regimento|ata|alvar[aá]|licen[cç]a|declara[cç][aã]o|atestado|boletim|laudo|"
    r"exame|receita|prontu[aá]rio)\b)"
)
_P_TITLE = rf"{_NOT_PARTICLE_NOUN}{_TITLE}"
_P_CAPS = rf"{_NOT_PARTICLE_NOUN}{_CAPS}"
_PARTICLE_NAME = re.compile(
    rf"\b("
    rf"{_P_TITLE}(?:{_GAP}{_P_TITLE})?{_GAP}d[aeo]s?{_GAP}{_P_TITLE}(?:{_GAP}(?:{_PARTICLE}{_GAP})?{_P_TITLE}){{0,2}}"
    rf"|{_P_CAPS}(?:{_GAP}{_P_CAPS})?{_GAP}D[AEO]S?{_GAP}{_P_CAPS}(?:{_GAP}(?:{_CAPS_PARTICLE}{_GAP})?{_P_CAPS}){{0,2}}"
    rf")"
)
# Name followed by role predicate ("Isis Araújo é colaboradora"), PII tag ("Nina Mendes (84)..."),
# or legal appositive ("LARA DA CUNHA, CPF <CPF_1>").
_POST_CONTEXT = re.compile(
    rf"\b({_any_case(1)})"
    rf"(?=(?:,{SP}{{0,3}}|{SP}{{1,3}}\(?)(?:(?i:cpf|rg|cnh|pis|cnpj|inscrit[oa]|portador(?:a)?|nascid[oa]|brasileir[oa])\b|<(?:CPF|RG|CNH|PIS|PHONE|EMAIL)_\d+>)"
    rf"|{SP}{{1,3}}(?i:[eé]|foi|era){SP}{{1,3}}(?:(?i:um[a]?|o|a){SP}{{1,3}})?(?i:{_ROLE}|s[oó]ci[oa]|propriet[aá]ri[oa])\b)"
)
# Chat transcript speaker: "[14:32] Laís Raquel Rodrigues: Olá"
_CHAT_SPEAKER = re.compile(rf"\[\d{{1,2}}:\d{{2}}(?::\d{{2}})?\]{SP}{{1,3}}({_any_case(1)})(?=\s?:)")
PERSON_PATTERNS = (_INTRO, _FIELD, _HEADER, _CHAT_SPEAKER, _WEAK, _GREETING, _POST_CONTEXT, _PARTICLE_NAME)

_STREET = r"\b(?i:Rua|Avenida|Av\.?|Travessa|Alameda|Pra[çc]a|Rodovia|Estrada)\s{1,5}"
_NUMBER = r"(?:,\s{0,5}(?:n[º°.o]{0,2}\s{0,5})?(?:\d{1,5}\b|[sS]/[nN][º°]?)|\s{1,5}n[º°]\s{0,5}\d{1,5}\b)"
# After the number: ", Bairro, Cidade/UF" (CEP was already replaced by a tag)
_SEGMENT = (
    rf"{_NOT_NAME}[{_UP}0-9][\w.º°]{{0,30}}"
    rf"(?:{SP}(?:(?:d[aeo]s?|e){SP})?{_NOT_NAME}[{_UP}0-9][\w.º°]{{0,30}}){{0,5}}"
)
_TAIL = rf"(?:\s?(?:,|{DASH}|/)\s?{_SEGMENT}){{0,6}}"
ADDRESS_PATTERNS = (
    # Title Case street, number optional
    re.compile(
        rf"{_STREET}(?:(?:d[aeo]s?|Dr\.?|Pe\.?|Gov\.?|Pres\.?)\s{{1,5}}){{0,3}}"
        rf"[{_UP}0-9][\w-]{{0,40}}"
        rf"(?:\s{{1,5}}(?:(?:d[aeo]s?|e)\s{{1,5}})?[{_UP}0-9][\w-]{{0,40}}){{0,4}}"
        rf"(?:{_NUMBER}{_TAIL})?"
    ),
    # Any casing, but then the house number is required
    re.compile(
        rf"\b(?i:rua|avenida|av\.?|travessa|alameda)\s{{1,5}}[^\W\d]{{1,30}}"
        rf"(?:\s{{1,3}}[^\W\d]{{1,30}}){{0,5}}{_NUMBER}{_TAIL}"
    ),
)
