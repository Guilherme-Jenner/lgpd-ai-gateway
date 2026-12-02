# Segurança

Projeto em **beta**: a detecção é parcial e não houve auditoria de segurança independente.
Antes de usar com dados pessoais reais, valide com textos do seu domínio e leia as
[limitações conhecidas](README.md#limitações-conhecidas).

## Como reportar

Não abra issue pública para vulnerabilidades. Use **Security → Report a vulnerability**
neste repositório (relato privado do GitHub). Não inclua dados pessoais reais no relato:
use CPFs e CNPJs fictícios.

Interessa especialmente: dado mascarado que chega ao provedor, um tenant que acessa dados de
outro, contorno de cota ou autenticação e entradas que travam o servidor.

Um formato de dado que o detector ainda não reconhece não é vulnerabilidade se estiver em
"Limitações conhecidas" no README; nesse caso, abra uma issue comum.

## Responsabilidade de quem implanta

O Docker Compose traz um proxy com HTTPS (certificado autoassinado) e limite de requisições por IP,
e há um script de backup e restauração do banco. Quem implanta precisa instalar um certificado
válido, agendar e testar os backups, trocar a senha padrão do PostgreSQL, rotacionar as chaves e
definir a retenção dos dados (`AUDIT_RETENTION_DAYS`).
