# LGPD AI Gateway e `lgpd-guard`

[![CI](https://github.com/Guilherme-Jenner/lgpd-ai-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Guilherme-Jenner/lgpd-ai-gateway/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/lgpd-guard)](https://pypi.org/project/lgpd-guard/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

> **v0.2.0 (Beta).** A técnica é **pseudonimização** (reversível), não anonimização definitiva, e a
> detecção em texto livre é parcial: valide com textos do seu domínio antes de usar em produção e veja
> as [limitações conhecidas](#limitações-conhecidas).

Um gateway entre a sua aplicação e os modelos de IA (Gemini, OpenAI, Claude). Ele troca dados
pessoais brasileiros por etiquetas antes de enviar o texto ao provedor e coloca os valores de volta
na resposta, inclusive durante o streaming.

```text
Você envia:        Cliente: Maria da Silva, CPF 529.982.247-25, quer a 2ª via.
O provedor recebe: Cliente: <PERSON_1>, CPF <CPF_1>, quer a 2ª via.
Você recebe:       Maria da Silva (CPF 529.982.247-25), sua 2ª via...
```

Há duas formas de usar:

- **Gateway completo** (FastAPI + PostgreSQL/pgvector), compatível com OpenAI (`/v1/chat/completions`) e Anthropic (`/v1/messages`).
- **Pacote [`lgpd-guard`](https://pypi.org/project/lgpd-guard/)** (`pip install lgpd-guard`), sem dependências, sozinho ou como guardrail do LiteLLM.

## Como funciona

```mermaid
flowchart LR
    A["Sua aplicação"] -->|"chave do gateway"| B["FastAPI"]
    B --> C["1. Mascara dados"]
    C --> D["2. Escolhe o modelo"]
    D -->|"sem dado detectado, 1 mensagem"| E{"3. Cache semântico do tenant"}
    E -->|"achou"| H["6. Restaura e responde"]
    E -->|"não achou"| F["4. Cotas: dia, semana, mês, global"]
    D -->|"com dado detectado"| F
    F --> G["5. Gemini → OpenAI → Claude"]
    G --> H
```

## O que ele detecta

| Dado | Como |
| --- | --- |
| CPF | Dígitos verificadores, ou logo após "CPF" (mesmo com dígito errado) |
| CNPJ | Dígitos verificadores; numérico e **alfanumérico** (emitido desde 31/07/2026) |
| Cartão | Prefixo da bandeira e Luhn |
| E-mail | Formato |
| Telefone | DDD válido, ou logo após "Telefone"; números soltos dependem do contexto |
| CEP | Com hífen, ou logo após "CEP" |
| RG, CNH, PIS, título de eleitor | Só após o rótulo ("RG: ...") |
| Conta, agência, placa e IP | Só após o rótulo |
| Data de nascimento | Só perto de "nascimento" ou "nascido" |
| Saúde (CNS, CID, diagnósticos) | CNS (15 dígitos, Módulo 11) ou rótulo; CID-10/11 após rótulo; diagnósticos clínicos explícitos |
| Chave Pix aleatória | UUID perto de palavras como "pix" ou "chave" |
| Nome | `light`: campos, cargos e apresentações. `spacy`: também nomes soltos |
| Endereço | Logradouro com inicial maiúscula, ou em minúsculas com número |

Um nome completo achado uma vez é mascarado em toda a requisição.

### Modo de nomes

| `NER_MODE` | Acha | Custo |
| --- | --- | --- |
| `off` | Nenhum nome ou endereço | Nenhum |
| `light` (padrão) | Nomes com contexto | Cerca de 1 ms por página |
| `spacy` | Também nomes sem contexto | Cerca de 15 ms por página, uns 570 MB de modelo e cerca de 950 MB de RAM |
| `strict` | Também lugares, pois o modelo confunde sobrenomes (Dias, Luz) com lugares | O mesmo, com mais texto mascarado à toa |

No Docker, defina `NER_MODE=spacy` (ou `strict`) e `SPACY_MODEL=pt_core_news_lg` no `.env` e reconstrua.
Se o modelo faltar, o gateway não inicia. O modelo tem licença própria (CC BY-SA 4.0).

Também há:

- **Streaming:** restaura etiquetas cortadas entre pedaços (`<CP` + `F_1>`).
- **Cotas** por dia, semana e mês, por tenant, mais um teto global. Cada chamada reserva o pior caso
  e depois acerta com os **tokens reais** e o preço do modelo que respondeu.
- **Fallback** entre provedores quando um deles falha.
- **Auditoria no banco**, só com HMAC-SHA256 separado por tenant. Se não der para gravar, a chamada é
  bloqueada. `POST /v1/audit/search` responde quando um valor foi mascarado, sem guardá-lo.
- **Cache semântico com validade**, que não mistura perguntas com números ou negações diferentes.
- **Painel `/xray`**, que mostra o texto mascarado que saiu para o provedor.
- **JSON numérico e modo sombra (`SHADOW_MODE=true`):** mascara dados em números puros JSON (ex.: `{"cpf": 52998224725}`) e permite rodar em *dry-run* medindo o vazamento real antes de ativar o bloqueio.
- **Aviso ao modelo e políticas por tipo (`PLACEHOLDER_HINT_ENABLED`, `PII_POLICIES_JSON`):** permite mascarar, bloquear (`422`) ou rotear para modelo local conforme a entidade detectada.
- **Governança de ferramentas e idempotência:** restauração seletiva (`TOOL_RESTORE_ALLOWLIST`), confirmação antes de ações críticas (`TOOL_CONFIRM_REQUIRED` + `X-Confirmation-Id`) e `Idempotency-Key`.

| Endpoint (sempre do próprio tenant) | Uso |
| --- | --- |
| `POST /v1/chat/completions`, `GET /v1/models` | API no formato da OpenAI |
| `POST /v1/messages` | API no formato da Anthropic (Claude Code / SDKs) |
| `GET/POST /v1/tools/confirmations/{id}[/approve\|/reject]` | Aprovação de ferramentas críticas |
| `GET /v1/audit`, `POST /v1/audit/search` | Auditoria |
| `GET /v1/usage` | Gasto por período, em USD |
| `DELETE /v1/cache` | Apaga o cache do tenant |
| `GET /health`, `GET /health/ready`, `GET /metrics` | Saúde, prontidão do banco e métricas Prometheus (autenticado) |

## Limitações conhecidas

**Detecção.** Passam sem máscara:

- no modo `light`, nome solto sem partícula nem contexto ("Ana Souza quer cancelar");
- nome em minúsculas sem contexto (fora de papéis, rótulos, saudações ou apresentações como "meu nome é");
- documento, conta ou data de nascimento sem rótulo por perto; chave Pix sem contexto;
- dados de saúde em texto livre fora de diagnósticos explícitos ou condições mapeadas;
- imagens e arquivos.

Os modos `spacy` e `strict` podem marcar palavras comuns como nome e são lentos com textos enormes: até 8 s no corpo
máximo de 128 mil caracteres, em um PC. Rodam fora do laço principal, uma requisição por vez.

**LGPD.** A técnica é **pseudonimização**, não anonimização: é reversível por quem tem o mapa.
Trate os dados como pessoais. Este projeto não garante conformidade com a LGPD nem substitui
avaliação jurídica.

**Gateway.**

- Um dado **não detectado** pode ficar no cache até vencer (7 dias por padrão; `CACHE_ENABLED=false`
  desliga) e vai para a API de embeddings.
- Os preços embutidos são de 29/11/2026 e podem mudar; chamadas de embeddings ao cache semântico usam o preço de `gemini-embedding-001` na cota.
  Stream interrompido é cobrado por estimativa.
- A API aceita texto, `response_format` (`text`, `json_object`, `json_schema`) e `tools` (com mascaramento e restauração segura em JSON). Imagens e `n > 1` são **recusados**. Claude que não aceita
  `temperature` é chamado sem ela.
- Com o banco fora, as chamadas respondem 503 após cerca de 10 s.
- No Docker, o Nginx gera certificado autoassinado se `./certs/fullchain.pem` e `privkey.pem` não existirem; em produção, monte certificados válidos em `./certs/`, configure `TRUSTED_PROXY_CIDR` se houver balanceador na frente (sem isso, ou em rede bridge sem IP real repassado, os clientes dividem o mesmo IP de origem no container) e agende backups com `python scripts/db_backup.py backup`.
- Camadas gratuitas de IA podem usar o conteúdo enviado; confira os termos do seu provedor.

## Como rodar

### Docker

```bash
cp .env.example .env      # Windows: copy .env.example .env
# preencha GATEWAY_API_KEY, AUDIT_HMAC_SECRET e ao menos um provedor
docker compose up -d --build
```

- Painel: <https://localhost:8443/xray> (cole a `GATEWAY_API_KEY` no topo; a porta `8080` redireciona para HTTPS)
- Open WebUI: <http://localhost:3000>
- Documentação da API: <https://localhost:8443/docs>

Por padrão, o proxy Nginx aplica TLS 1.2/1.3, HSTS e limite de `10 req/s` (`burst=20`) e `30` conexões simultâneas por IP (retornando `429`). Para usar certificado próprio, coloque `fullchain.pem` e `privkey.pem` em `./certs/`.

### Local, sem banco

Sem `DATABASE_URL`, cache e cotas ficam em memória. Sem chave de provedor, um modelo falso responde.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate   |   Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps
uvicorn app.main:app --port 8000
```

### Chamada

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $GATEWAY_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Resuma: CPF 529.982.247-25 pediu 2a via"}]}'
```

### Só o pacote

```python
from lgpd_guard import BrPiiProtector

protector = BrPiiProtector(enable_ner=True)
masked, mapping, kinds = protector.mask_texts(["Cliente: Maria da Silva, CPF 529.982.247-25"])
# masked[0] == "Cliente: <PERSON_1>, CPF <CPF_1>"
protector.restore(masked[0], mapping)
```

### Guardrail do LiteLLM

Crie `custom_guardrail.py` ao lado do `config.yaml`:

```python
from lgpd_guard.litellm_guardrail import LgpdLiteLlmGuardrail
```

```yaml
guardrails:
  - guardrail_name: lgpd
    litellm_params:
      guardrail: custom_guardrail.LgpdLiteLlmGuardrail
      mode: [pre_call, post_call]
      default_on: true
      ner_mode: light   # ou spacy, strict
```

Testado com o proxy do LiteLLM em chat, com e sem streaming, nos modos `light`, `spacy` e `strict`. Outros endpoints são
recusados, para não vazar texto sem máscara. O mapa de dados fica na memória do processo.

## Testes

```bash
pip install -r requirements-dev.txt
pytest -q
python -m evals.run_evals
```

`evals` é uma **suíte de regressão** com textos escritos pelos autores e a lista de lacunas
conhecidas. Serve para notar quebras, **não** para estimar acertos.

## Comparação com outras ferramentas

Dados públicos e **sintéticos**, de outros autores. Um dado só conta quando sai inteiro coberto.
Presidio usa o modelo português grande; "+ BR" soma regras de CPF, CNPJ e CEP feitas por nós.
No conjunto principal, os 2.000 textos medidos (linhas 8000 a 10000) não orientaram nenhuma
correção. Os outros três conjuntos **foram consultados durante o ajuste** e não são teste cego.

**2.000 documentos de [privacy-filter-br](https://huggingface.co/datasets/lucianfialho/privacy-filter-br-dataset)**

| % coberto | light | spacy | strict | tarja 0.12 | Presidio | Presidio + BR |
| --- | --- | --- | --- | --- | --- | --- |
| CPF | 99,9 | 99,9 | 99,9 | 99,9 | 18,5 | 99,9 |
| CNPJ | 100 | 100 | 100 | 100 | 8,3 | 100 |
| E-mail | 99,8 | 99,8 | 99,8 | — | 99,4 | 99,4 |
| Telefone | 99,9 | 99,9 | 99,9 | 76,5 | 76,7 | 76,7 |
| CEP | 99,1 | 99,1 | 99,1 | 83,5 | 3 | 54,7 |
| PIS | 93,7 | 93,7 | 93,7 | **99,3** | 23,4 | 14,4 |
| CNH | 84,8 | 84,8 | 84,8 | **100** | 23,8 | 18,1 |
| RG | 89 | 89 | 89 | — | 1,9 | 0 |
| Endereço | 84,3 | 84,3 | **88,2** | — | 0 | 0 |
| Nome | 91,2 | 98,4 | **98,7** | — | 94,1 | 94,1 |
| Qualquer data | 14,9 | 14,9 | 14,9 | — | 100 | 100 |
| Documentos sem vazamento | 82,5 | 84,5 | **84,8** | 0,1 | 11,4 | 37,6 |
| Mediana por texto (ms) | **2,9** | 23 | 23,2 | 4,7 | 36,9 | 27,5 |

**Outros dados** (usados também para ajustar o código)

| | light | spacy | strict | Presidio |
| --- | --- | --- | --- | --- |
| Nomes, [nym-pii](https://huggingface.co/datasets/Wismut/nym-pii-multilingual-data) em português (273 textos) | 52,4 | 93,4 | **97,7** | 95,1 |
| Textos sem vazamento, nym-pii | 36,6 | 53,9 | **59,4** | 47,6 |
| Nomes, [corpus-synthetic-lgpd](https://huggingface.co/datasets/celiudos/corpus-synthetic-lgpd) (105 documentos longos) | 49,9 | 83,8 | **85,4** | 76,1 |
| Falso alarme, [pii-br-synthetic](https://huggingface.co/datasets/ai-safety-brazil/pii-br-synthetic) | **2** | 2,2 | 15,4 | 74,5 |

O tarja teve 19,6% de falso alarme e vence em CNH e PIS. O Presidio cobre datas e lugares de
propósito, por isso tem mais falso alarme e vence em datas. No modo `light`, o Presidio cobre mais
nomes que o `lgpd-guard` no conjunto principal, no nym-pii e no corpus longo.

Ressalvas: o conjunto principal tem rótulos incompletos e formatos parecidos com os dados de treino
que estudamos. No corpus longo, não contamos títulos ("Sr.", "Dra."), para todas as ferramentas.
Dados sintéticos não preveem o resultado em textos reais. Todos os números:
[benchmark_results.json](evals/benchmark_results.json). Para repetir: `pip install -e ".[bench]"`,
`python -m spacy download pt_core_news_lg` e `python -m evals.benchmark_external`.

## Configuração

| Variável | Padrão | Uso |
| --- | --- | --- |
| `GATEWAY_API_KEY` | vazio | Chave única do gateway (tenant `default`) |
| `TENANT_API_KEYS_JSON` | vazio | Uma chave por tenant: `{"chave":"tenant"}` |
| `ALLOW_ANONYMOUS_TENANTS` | `false` | Só desenvolvimento: sem chave configurada, aceita qualquer Bearer |
| `AUDIT_HMAC_SECRET` | aleatório por processo | Segredo dos hashes; **obrigatório** com `DATABASE_URL` |
| `AUDIT_RETENTION_DAYS` | `180` | Depois disso, a auditoria é apagada |
| `CACHE_ENABLED`, `CACHE_TTL_HOURS` | `true`, `168` | Cache e validade |
| `MAX_OUTPUT_TOKENS` | `2048` | Teto por resposta, que também define a reserva de cota |
| `MODEL_PRICES_JSON` | vazio | `{"modelo":[entrada,saída]}` em USD por 1M de tokens; sem preço, usa um valor alto |
| `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | vazio | Provedores |
| `GEMINI_PRIMARY_MODEL` | `gemini-3-flash-preview` | Modelo forte |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.1-flash-lite` | Modelo rápido e fallback |
| `OPENAI_MODEL` | `gpt-6-luna` | Modelo OpenAI |
| `OPENAI_BASE_URL` | API da OpenAI | Outro provedor compatível |
| `ANTHROPIC_MODEL` | `claude-haiku-5-5` | Modelo Claude |
| `NER_MODE` | `light` | Nomes e endereços: `off`, `light`, `spacy` ou `strict` |
| `SPACY_MODEL` | `pt_core_news_lg` | Modelo dos modos `spacy` e `strict` |
| `DAILY_QUOTA_USD`, `WEEKLY_QUOTA_USD`, `MONTHLY_QUOTA_USD` | `1`, `5`, `20` | Cotas por tenant |
| `GLOBAL_DAILY_QUOTA_USD` | `15` | Teto diário do servidor |
| `TENANT_LIMITS_JSON` | vazio | `{"tenant":{"daily":2,"weekly":10,"monthly":30}}` |
| `DATABASE_URL` | vazio | PostgreSQL com pgvector |
| `ENABLE_XRAY` | `true` | Painel `/xray` |
| `HTTPS_PORT`, `HTTP_PORT` | `8443`, `8080` | Portas do proxy Nginx (`8080` redireciona para HTTPS) |
| `RATE_LIMIT_RPS`, `RATE_LIMIT_BURST`, `CONN_LIMIT_PER_IP` | `10r/s`, `20`, `30` | Limite de requisições e conexões por IP no Nginx |
| `TRUSTED_PROXY_CIDR` | `127.0.0.1/32` | CIDR de balanceador confiável autorizado a informar o IP real em `X-Forwarded-For` |
| `UVICORN_WORKERS` | `1` (`2` no Compose) | Processos Uvicorn no container; `/xray/traces` usa o PostgreSQL quando há `DATABASE_URL` (`/metrics` mantém contadores em memória por processo) |

## Estrutura

```text
lgpd_guard/   pacote independente: validação, detecção, streaming e LiteLLM
app/          gateway: domain, application, infrastructure e api
evals/        suíte de regressão e lacunas conhecidas
tests/        testes automatizados
```

## Contribuir

Veja [CONTRIBUTING.md](CONTRIBUTING.md) e [SECURITY.md](SECURITY.md).
Licença [Apache-2.0](LICENSE).
