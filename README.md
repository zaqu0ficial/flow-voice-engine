# Flow Voice Engine

Engine experimental de voz do Money Flow. O objetivo é criar uma identidade vocal própria e executar a síntese sem uma API paga por áudio.

## Estado atual

**Fase 1 — prova de conceito local.** Este projeto começa com o modelo aberto Paradee-8M Pt-BR (voz masculina Alex) para validar a geração de áudio em português brasileiro. Essa voz é apenas uma base de avaliação; ainda não é a identidade vocal exclusiva do Flow.

- O modelo roda localmente no computador durante os testes.
- Não há API comercial de TTS nem cobrança por geração.
- O download inicial dos pesos requer internet.
- O processamento usa CPU local; velocidade e memória dependem do equipamento.
- A integração com o navegador/Money Flow só será feita após validar qualidade, licença, desempenho e compatibilidade.

## Requisitos

- Python 3.10 ou superior
- Conexão com a internet no primeiro uso para baixar o modelo
- CPU compatível e memória disponível

## Executar a prova de conceito

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python engine/generate.py "Olá, chefe. Eu sou o Flow. Estou analisando suas informações financeiras." --output flow-teste.wav
```

Linux/macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
python engine/generate.py "Olá, chefe. Eu sou o Flow. Estou analisando suas informações financeiras." --output flow-teste.wav
```

O primeiro uso baixa o modelo do Hugging Face para o cache local. As próximas gerações reutilizam os arquivos baixados.

## Próximas etapas

1. Ouvir e avaliar a voz Alex em frases reais do Flow.
2. Testar em máquinas e celulares de desempenho diferente.
3. Investigar adaptação/treinamento de uma identidade vocal original com licença compatível.
4. Criar o adaptador de inferência no navegador, se a qualidade e o desempenho forem adequados.
5. Integrar ao Money Flow por uma alteração isolada e revisável, mantendo o Gemini como cérebro e sem fallback de resposta em texto.

## Licenças

O código deste repositório será publicado sob MIT. O modelo Paradee-8M Pt-BR é um artefato de terceiros publicado sob Apache-2.0; consulte a licença e os avisos do repositório original antes de redistribuir pesos ou incorporá-los a uma distribuição.

Modelo: https://huggingface.co/eraldohug/Paradee-8M-PtBr
