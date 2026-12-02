# Como contribuir

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate   |   Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e . --no-deps
pytest -q
```

- **Nunca** use dados pessoais reais em testes, issues ou exemplos. Use números fictícios com
  dígito verificador válido.
- Todo novo padrão precisa de três testes: um que mascara, um parecido que **não** mascara e o
  teste de tempo com entrada hostil (`test_masking_time_is_bounded_on_hostile_input`).
- Limite todos os quantificadores das expressões regulares (`{1,64}`, não `+`).
- Ao fechar um item de `known_gaps` em `evals/dataset_br.json`, mova-o para `pii_cases` e
  atualize as limitações no README.
- Contribuições são aceitas sob a licença Apache-2.0 do projeto.
