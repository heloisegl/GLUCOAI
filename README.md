# CGMacros — recomendação experimental para glicose

Projeto acadêmico de Introdução à Inteligência Artificial com o dataset CGMacros. O objetivo é usar o histórico de um participante em D1–D6 para avaliar planos comportamentais hipotéticos em D7–D9 e procurar, por algoritmo genético, um plano associado à menor **glicose média prevista para D9** pela MLP.

> **Uso acadêmico, não clínico.** A diferença entre previsões do modelo não comprova que um comportamento causaria redução de glicose. O sistema não é orientação médica, não substitui profissionais de saúde e pode explorar erros da rede neural.

## Etapas do projeto

### Etapa 1 — Pré-processamento

`preprocessing.py` carrega e padroniza os CSVs, organiza os dados por participante/dia, trata valores ausentes e inconsistentes e gera as tabelas processadas. Os splits são feitos por participante; o imputador e o scaler são ajustados com participantes do treino. A calibração dos sensores, imputação de macros e interpolação são limitadas a D1–D6, evitando usar informações futuras ao construir o histórico prospectivo.

Saídas principais: `data/processed/daily_features.csv`, `dataset_wide.csv`, `splits.json` e `data/processed/model_ready/`.

### Etapa 2 — Rede neural

O projeto mantém a MLP day-level original (`model.py` e `models/day_level_mlp.*`) e inclui uma MLP wide treinada para o objetivo direto desta recomendação:

- Entradas: resumo comportamental e glicêmico de D1–D6, perfil disponível e comportamentos planejados D7–D9.
- Alvo: `target_d9_gl_mean`, em mg/dL.
- O dataset wide possui 170 features numéricas candidatas; 22 constantes no treino são removidas pelo pré-processador. A MLP usa as 148 restantes.
- Arquitetura: uma camada oculta de 32 neurônios, ReLU, dropout 0,3 e saída linear. A MLP é treinada em PyTorch com Adam, MSE e early stopping na validação.
- Imputação mediana e StandardScaler são ajustados somente no conjunto de treino. O clipping de features padronizadas em ±5 é aplicado consistentemente a treino, validação, teste e inferência.
- Os splits wide são por participante: 25 treino, 9 validação e 9 teste.
- Fonte dos dados: `data/raw/cgmacros-1.0.0/`: 45 CSVs de participantes; `data/processed/participants.csv` também contém 45 linhas, das quais 43 são elegíveis. A verificação final reconstrói o pipeline nessa pasta e compara os dados diários, tabela wide, participantes, relatório de qualidade e contagem da série minuto com `data/processed/`.

Na validação integrada mais recente, a MLP obteve MAE 16,64 mg/dL, RMSE 20,90 mg/dL e R² 0,559 no teste. A baseline de média do treino obteve MAE 28,73 mg/dL. O teste não foi usado para ajustar pesos nem hiperparâmetros (ver Limitações adicionais). A política temporal anterior foi corrigida antes de regenerar os dados e treinar este modelo.

Resultados da última execução, registrados em `models/wide_mlp_metrics.json`:

| Conjunto | MLP MAE | MLP RMSE | MLP R² | Baseline: média do treino, MAE |
|---|---:|---:|---:|---:|
| Validação | 4,60 mg/dL | 6,64 mg/dL | 0,906 | 16,18 mg/dL |
| Teste | 16,64 mg/dL | 20,90 mg/dL | 0,559 | 28,73 mg/dL |

O teste não foi usado para ajustar pesos nem hiperparâmetros (ver Limitações adicionais). Há somente nove participantes no teste, portanto as métricas têm incerteza relevante. A validação integrada final confirmou a primeira camada, as 148 features e a transformação do pré-processador/clipping.

### Etapa 3 — Algoritmo genético e recomendação

`genetic_algorithm.py` implementa uma busca minimizadora com população inicial incluindo o baseline, seleção por torneio, crossover, mutação, elitismo, seed configurável, critério de parada e histórico por geração. O avaliador é injetável; a integração normal em `recommendation.py` usa a MLP wide carregada e avalia candidatos em lote.

Na integração padrão, cada cromossomo é o índice de uma trajetória comportamental completa D7–D9 observada em um participante do conjunto de treino. O espaço discreto contém 23 trajetórias com suporte válido para o participante 19. Café da manhã, almoço e demais comportamentos vêm juntos da trajetória observada; não são otimizados livremente, o que evita combinações artificiais quando refeições têm nutrientes padronizados. A quantidade de lanches permanece ligada aos nutrientes da trajetória, e a validação rejeita zero calorias com lanches positivos. O GA usa seleção por torneio, crossover, mutação, elitismo, seed e parada por paciência; o avaliador real monta as features wide e usa a MLP. O histórico D1–D6 e o perfil do participante são preservados; horários e medidas de wearable não são geneticamente alterados. Totais são recalculados a partir dos macros por refeição.

Como o espaço observado é pequeno, a validação também enumera todas as trajetórias suportadas para o participante 19: entre 23 candidatas válidas, o mínimo previsto exato foi **105,20 mg/dL**, trajetória do participante 12 do treino. O AG encontrou esse mesmo mínimo em **4 das 5 seeds**; a seed 42 encontrou 107,10 mg/dL. A enumeração é uma verificação de qualidade, não substitui o algoritmo genético. Suporte univariado por min/max não garante suporte de combinações multivariadas nem validade clínica.

## CGMacros AI Lab

O módulo `ai_lab/` oferece validadores, testes automatizados e relatórios JSON. Os 30 testes da validação mais recente cobrem entradas/saídas, compatibilidade do modelo, suporte empírico, reconstrução de unidades, cromossomos, consistência de lanches, operadores genéticos, determinismo, elitismo, bloqueio de contexto fora do treino e integração local. Testes genéticos usam dados sintéticos e avaliadores controlados; não dependem do treinamento real.

A demonstração integrada é executada por `run_demo.py`. A execução validada usa o participante 19 do split de teste, somente seu histórico D1–D6 e trajetórias candidatas observadas em participantes de treino. Seu baseline é a trajetória de treino mais próxima por histórico e perfil disponível; não é um baseline pessoal. Com seed 42, a previsão para esse comparador foi 117,73 mg/dL e para o melhor candidato 107,10 mg/dL (diferença prevista −10,63 mg/dL). A repetição da seed 42 reproduziu exatamente os valores e o plano. Cinco seeds distintas produziram duas soluções nesta biblioteca: 105,20 mg/dL em quatro seeds e 107,10 mg/dL na seed 42. Isso é uma demonstração de otimização individual baseada no modelo, não uma avaliação de eficácia. Participantes sem histórico completo ou sem candidatos/baseline dentro do suporte são bloqueados, sem plano ou previsão; resultados antigos que ignoravam o suporte estão preservados em `ai_lab/historical_seed_runs.json` e invalidados.

### Cobertura de todos os participantes do teste

Foi executado o mesmo avaliador e a configuração oficial (seed 42, população 30, até 30 gerações) nos nove participantes do split de teste. Todos receberam somente D1–D6; D7–D9 observados não participaram da seleção. O participante 19 é mostrado porque foi o **único dos nove** cuja entrada e ao menos um template passaram pelas regras de suporte atuais. A tabela completa evita ocultar bloqueios; esse critério não torna o caso representativo.

| Participante | Status | Motivo do bloqueio / suporte | Referência prevista (mg/dL) | Melhor prevista (mg/dL) | Diferença prevista (mg/dL) |
|---:|---|---|---:|---:|---:|
| 6 | Bloqueado | `hist_hr_mean` fora do suporte fixo | — | — | — |
| 10 | Bloqueado | `d7_breakfast_hour` fora do suporte | — | — | — |
| 19 | Suportado | 23 trajetórias de treino válidas | 117,73 | 107,10 | −10,63 |
| 22 | Bloqueado | Perfil fora do suporte: age, bmi, hdl, triglycerides, vldl, weight_lb | — | — | — |
| 30 | Bloqueado | Perfil/histórico fora do suporte: `chol_hdl_ratio`, `hist_breakfast_calories`, `hist_breakfast_carbs`, `hist_breakfast_fat`, `hist_gl_std` | — | — | — |
| 32 | Bloqueado | Histórico D1–D6 sem `dinner_hour` utilizável | — | — | — |
| 39 | Bloqueado | `d3_gl_mean` e `hist_gl_std` fora do suporte | — | — | — |
| 45 | Bloqueado | `homa_ir` e `insulin` fora do suporte | — | — | — |
| 46 | Bloqueado | Perfil/histórico fora do suporte: cholesterol, d6_gl_mean, hist_gl_std, ldl, non_hdl | — | — | — |

O relatório estruturado correspondente é `ai_lab/test_coverage_report.json`. Nenhum limite foi relaxado para aumentar a cobertura.

## Metodologia

- Os arquivos-fonte são os 45 CSVs de participantes em `data/raw/cgmacros-1.0.0/`; o rebuild de proveniência da validação reproduziu as saídas processadas.
- Separação por participante: 25 treino, 9 validação e 9 teste; nenhum participante aparece em mais de um split.
- Calibração de sensores, imputação de macros e interpolação do histórico ficam restritas a D1–D6. Um teste de invariância temporal verifica que mudanças posteriores não alteram as features históricas.
- Bounds e templates de recomendação são derivados apenas do treino. Candidatos e contexto fixo fora do min/max do treino são bloqueados antes da previsão; clipping ±5 não substitui o filtro OOD.
- O teste não foi usado para ajustar a MLP ou escolher hiperparâmetros. O participante de teste é usado apenas no experimento prospectivo ilustrativo.
- Os testes sintéticos usam diretórios temporários/dados em memória. O único resultado sintético do relatório do AI Lab é o objetivo quadrático do GA, claramente identificado e separado dos dados/métricas CGMacros.

`ai_lab/final_validation.py` executa os testes, o verificador de dados, checagens de compatibilidade/paridade e a demonstração; grava `ai_lab/final_validation.json`. `ai_lab/dashboard.py` gera um painel HTML local, sem dependências externas. `ai_lab/web_app.py` serve o painel e disponibiliza uma interface local para escolher participantes elegíveis do split de teste, visualizar apenas D1–D6 e executar a busca. A interface limita os arquivos servidos e vincula o servidor a loopback. A demonstração final validada usa o participante 19; outros participantes podem ser bloqueados se faltarem dados históricos ou suporte empírico.

## Estrutura principal

| Caminho | Finalidade |
|---|---|
| `preprocessing.py` | Pipeline de preparação e divisão dos dados |
| `model.py` | MLP, treino, avaliação, persistência e previsão |
| `genetic_algorithm.py` | Operadores, configuração e busca genética |
| `recommendation.py` | Montagem wide e integração entre GA, pré-processador e MLP |
| `run_demo.py` | Demonstração prospectiva, relatório e gráfico |
| `ai_lab/train_wide_model.py` | Treinamento reproduzível da MLP wide |
| `ai_lab/validation.py` | Validadores de dados, modelo, previsões e recomendações |
| `ai_lab/tests/test_ai_lab.py` | Testes automatizados unitários, majoritariamente sintéticos |
| `ai_lab/run_tests.py` | Execução dos testes e geração de `ai_lab/report.json` |
| `ai_lab/final_validation.py` | Validação integrada, compatibilidade e estado de prontidão |
| `ai_lab/dashboard.py` | Geração do painel HTML local a partir dos relatórios |
| `ai_lab/web_app.py` / `ai_lab/static/dashboard.js` | Servidor loopback e interface interativa local |
| `ai_lab/pattern_support.py` | Experimento descritivo com trajetórias completas observadas no treino |
| `ai_lab/historical_seed_runs.json` | Resultados antigos identificados como extrapolação/OOD |
| `ai_lab/final_validation.json` | Resultado da última validação integrada |
| `ai_lab/dashboard.html` | Painel local dos relatórios atuais |
| `models/wide_mlp.pt` / `models/wide_mlp.json` | Pesos e configuração da MLP wide |
| `models/wide_mlp_metrics.json` | Métricas do treino e baseline |
| `ai_lab/demo_report.json` | Relatório da execução mais recente (pode indicar bloqueio) |
| `ai_lab/fitness_history_ood_historical.png` | Gráfico preservado da busca antiga, invalidada por OOD |
| `tests/test_model.py`, `tests/test_preprocessing.py` | Testes legados de modelo e pré-processamento |
| `tools/check_outputs.py` | Verificação da qualidade e integridade dos dados processados |
| `AUDITORIA_TECNICA_CGMACROS.md` | Auditoria inicial, histórico de implementação e auditoria final |

## Instalação e execução

Execute os comandos na raiz do repositório. É necessário Python e acesso às dependências listadas em `requirements.txt`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

Se precisar regenerar os dados processados, forneça a pasta que contém os CSVs brutos do CGMacros (`--raw` faz busca recursiva):

```bash
PYTHONPATH=. .venv/bin/python preprocessing.py --raw data/raw --out data/processed
```

Treine ou recrie o modelo wide antes da demonstração:

```bash
PYTHONPATH=. .venv/bin/python -m ai_lab.train_wide_model
```

Execute a demonstração integrada:

```bash
PYTHONPATH=. .venv/bin/python run_demo.py
```

Por padrão, a demonstração usa um participante elegível do split de teste e somente seu histórico D1–D6 para a busca. D7–D9 observados não são usados para selecionar o plano.
Um código de saída 3 significa que a execução foi bloqueada por falta de suporte empírico e não que tenha produzido uma recomendação.

## Testes e validações

```bash
PYTHONPATH=. .venv/bin/python -m ai_lab.run_tests
PYTHONPATH=. .venv/bin/python tests/test_model.py
PYTHONPATH=. .venv/bin/python tests/test_preprocessing.py
PYTHONPATH=. .venv/bin/python tools/check_outputs.py
PYTHONPATH=. .venv/bin/python -m ai_lab.final_validation
PYTHONPATH=. .venv/bin/python -m ai_lab.dashboard
```

Abra `ai_lab/dashboard.html` localmente após gerar o painel. A validação final atualiza o relatório da demonstração; uma execução bloqueada é registrada como tal, não como sucesso de recomendação.

Para usar os controles interativos, inicie o servidor local:

```bash
PYTHONPATH=. .venv/bin/python -m ai_lab.web_app
```

Abra `http://127.0.0.1:8765/` no navegador. A interface só expõe participantes elegíveis do split de teste e envia apenas o histórico D1–D6 à camada de recomendação. Uma resposta HTTP 409 indica bloqueio por falta de suporte; não representa falha mascarada nem recomendação.

## Limitações

- O algoritmo minimiza a **previsão** da MLP, não um efeito observado de intervenção. Uma busca pode explorar erros e extrapolações do modelo.
- O suporte feature-wise min/max é um filtro empírico baseado apenas no treino; não é uma fronteira clínica e não garante suporte de combinações multivariadas. Distâncias exibidas são diagnósticos descritivos, não probabilidades calibradas.
- O clipping das entradas padronizadas em ±5 não corrige extrapolação. O sistema rejeita candidatos fora do intervalo observado antes do clipping e bloqueia a demonstração se não existir baseline/candidato válido.
- Na auditoria de cinco seeds para o participante 19, quatro seeds encontraram 105,20 mg/dL previsto (diferença −12,53 mg/dL) e a seed 42 encontrou 107,10 mg/dL (diferença −10,63 mg/dL). As execuções pararam por paciência entre 11 e 17 gerações. Essa instabilidade limitada entre trajetórias observadas não prova ótimo global, robustez clínica ou causalidade.
- A demonstração anterior para o participante 6 produziu diferenças previstas de −19,86 a −24,93 mg/dL em várias seeds, mas todos os candidatos avaliados extrapolaram pelo menos uma feature do treino. Esses números são apenas históricos e estão invalidados como recomendação.
- A diferença prevista no relatório da demonstração não é evidência clínica ou causal. O protótipo não deve orientar tratamento.
- O conjunto wide contém poucos participantes; o teste tem nove. Resultados de validação/teste não estabelecem generalização robusta.
- O verificador de dados reporta três avisos na execução atual: features extremas em validação/teste, macros corrigidos nos IDs 16 e 19 e possível sub-registro de refeições nos IDs 32 e 42.
- O cromossomo não define alimentos específicos nem uma prescrição de exercício. Features derivadas de wearable, horários e dados pessoais não são modificados.
- Trajetórias com zero lanches devem manter todos os nutrientes de lanche iguais a zero; trajetórias com lanches positivos devem informar calorias positivas. A validação rejeita planos que violem essa consistência.
- As faixas de genes são restrições computacionais ou derivadas dos dados de treino; não são limites nutricionais ou clínicos.
- O participante 6 continua sem candidato com suporte; o participante 32 não tem histórico suficiente de horário de jantar. O sistema registra esses bloqueios em vez de preencher silenciosamente dados ausentes.

Consulte [AUDITORIA_TECNICA_CGMACROS.md](./AUDITORIA_TECNICA_CGMACROS.md) para detalhes da auditoria, decisões técnicas, resultados finais e limitações.

## Limitações adicionais

- A diferença prevista (−10,63 mg/dL; entre seeds, de −10,63 a −12,53) é menor que o MAE de teste (16,64 mg/dL); está dentro da incerteza do modelo. A diferença de 1,9 mg/dL entre seeds é ruído.
- O conjunto de teste foi reavaliado a cada revisão do pipeline (inclui a correção do vazamento temporal e a adoção do clipping ±5 depois de inspecionar a demonstração de um participante de teste). As métricas de teste não são um holdout puro.
- Há 25 participantes de treino para 148 features. A métrica de validação (MAE 4,60) é otimista porque é usada no early stopping; a referência é o teste (MAE 16,64).
- Features futuras de wearable (hr_mean, mets_mean etc.) não são comportamentos controláveis; ficam fixas no histórico.
- O participante 19 é o único dos nove de teste que passou no critério de suporte (min/max por feature com 25 participantes, conservador). Ele ilustra a mecânica; não é evidência de eficácia.
