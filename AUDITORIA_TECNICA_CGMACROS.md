# Resumo executivo — estado final

**Atualizado em 2026-11-30 após execução integrada.** A validação de código, artefatos e demonstração passou; isso significa que o fluxo computacional foi executado e os bloqueios de suporte foram respeitados, não que a recomendação tenha validade clínica.

- **Correção temporal:** foi identificado e corrigido vazamento temporal na calibração/imputação/interpolação. Os artefatos atuais foram regenerados com a política explícita D1–D6.
- **MLP wide:** 148 features; teste MAE **16,64 mg/dL**, RMSE **20,90 mg/dL**, R² **0,559**. Baseline de média do treino no teste: MAE **28,73 mg/dL**. O teste tem nove participantes e não foi usado para tuning.
- **AI Lab:** **30 testes aprovados**, 0 reprovados e 0 ignorados.
- **Validação integrada:** status **`passed`**; compatibilidade MLP/pré-processador/148 features confirmada, splits disjuntos 25/9/9, clipping ±5 consistente, sem features-alvo/futuras no modelo. O gráfico e o relatório de demonstração têm `run_id` e hash correspondentes.
- **Demonstração atual:** participante 19 do teste, histórico D1–D6; referência = trajetória de treino mais próxima, participante 13, previsão **117,73 mg/dL**; melhor trajetória de treino, participante 15, previsão **107,10 mg/dL**; diferença prevista **−10,63 mg/dL**. Essa referência não é um baseline pessoal nem um contrafactual clínico.
- **Reprodutibilidade:** a repetição da seed 42 foi idêntica. Na auditoria de seeds 7, 17, 42, 99 e 123, quatro seeds encontraram 105,20 mg/dL e a seed 42 encontrou 107,10 mg/dL. Não houve violações de suporte/contexto ou avaliações inválidas. As execuções pararam por paciência após 11–17 gerações.
- **Cobertura do teste:** os nove participantes foram avaliados com somente D1–D6; 1 foi suportado (19) e 8 bloqueados. Nenhuma regra OOD foi relaxada.
- **Enumeração:** as 23 trajetórias suportadas foram avaliadas para o participante 19. O mínimo da biblioteca foi 105,2008 mg/dL (trajetória de treino do participante 12); o GA encontrou o mínimo em 4/5 seeds.
- **Dados:** `tools/check_outputs.py` terminou com **42 OK, 0 erros e 3 avisos**: extremos em features de validação/teste; macros corrigidos nos IDs 16 e 19; possível sub-registro de refeições nos IDs 32 e 42.
- **Resultados antigos invalidados:** a busca anterior para o participante 6 gerou previsão 105,49→80,56 mg/dL (−24,93 mg/dL), mas todos os candidatos avaliados extrapolaram o suporte do treino. Esses números permanecem apenas como histórico em `ai_lab/historical_seed_runs.json`.

Nenhuma diferença prevista é efeito clínico ou causal. A busca em trajetórias observadas do treino é pequena e observacional; o teste contém apenas nove participantes. Consulte a última seção para os comandos, evidências e limitações detalhadas.

---

# Auditoria inicial — preparação da Etapa 3

**Escopo e cronologia:** inspeção somente, antes da implementação posterior. As seções 1–10 abaixo documentam o estado do repositório naquele momento; descrições como “não existe”, propostas e limitações de então são históricas e não descrevem o estado final atual.

## 1. Visão geral da estrutura

```text
GLUCOAI/
├── README.md
├── requirements.txt
├── preprocessing.py                    Etapa 1
├── model.py                             Etapa 2
├── models/
│   ├── day_level_mlp.pt
│   └── day_level_mlp.json
├── notebooks/
│   ├── 01_exploracao_dados.ipynb
│   ├── 02_preprocessamento.ipynb
│   └── 03_rede_neural.ipynb
├── tests/
│   ├── test_preprocessing.py
│   └── test_model.py
├── tools/
│   ├── check_outputs.py
│   └── make_synthetic_data.py
└── data/
    ├── DataDictionary_CGMacros-00X.csv
    ├── DataDictionary_Bio.csv
    ├── raw/cgmacros-1.0.0/              Dataset, dicionários, licença e checksums
    └── processed/                       Tabelas processadas, splits e matrizes
```

O dataset bruto está em `data/raw/cgmacros-1.0.0/CGMacros/`. Contém `bio.csv`, tabelas auxiliares e 45 arquivos de participante no padrão `CGMacros-NNN/CGMacros-NNN.csv`. Os arquivos de microbioma e saúde intestinal não são consumidos pelo pipeline atual.

As principais saídas processadas estão em `data/processed/`: `minute_clean.csv.gz`, `daily_features.csv`, `input_D1_D6.csv`, `eval_D7_D9.csv`, `meals.csv`, `participants.csv`, `dataset_wide.csv`, `dataset_day_level.csv`, `splits.json`, `quality_report.csv`, `fingerstick_validation.csv` e `fingerstick_summary.csv`. As matrizes e pré-processadores estão em `data/processed/model_ready/wide/` e `data/processed/model_ready/day_level/`, com `X_*`, `y_*`, `ids_*`, `feature_columns.json`, `dropped_features.json` e `preprocessor.pkl`.

A Etapa 1 está implementada em `preprocessing.py` e nos dois primeiros notebooks; a Etapa 2 está em `model.py`, no notebook 03 e no artefato salvo. Não existem ainda `genetic_algorithm.py`, `recommendation.py` ou arquivos do CGMacros AI Lab.

As dependências listadas em `requirements.txt` incluem pandas, NumPy, scikit-learn, matplotlib, Jupyter e PyTorch.

## 2. Auditoria do pré-processamento

### Carregamento, participantes e dias

Em `preprocessing.py`, `find_participant_files` busca recursivamente nomes `CGMacros-<número>.csv`; o número extraído do nome é o `participant_id`. `load_participant_csv` padroniza os nomes de colunas, descarta colunas de índice sem nome e normaliza timestamps. Colunas que faltam em arquivos individuais são criadas como ausentes.

`clean_participant` cria uma grade de um minuto e numera os dias em `day`. Com a configuração atual `day_mode="first_full"`, D1 é a primeira data com pelo menos 80% de cobertura de glicose; minutos anteriores podem receber `day=0`. D7–D9 são marcados como avaliação; dias adicionais são `extra`. As constantes `INPUT_DAYS`, `EVAL_DAYS` e `TARGET_DAY` estão no início do módulo.

### Colunas e tratamento

`_COLUMN_ALIASES` padroniza, entre outras, `Libre GL` → `libre_gl`, `Dexcom GL` → `dexcom_gl`, `Calories (Activity)` → `cal_activity`, `Meal Type` → `meal_type`, além de calorias, carboidratos, proteína, gordura e fibra.

- **Glicose:** leituras fora de 40–400 mg/dL viram ausentes. `_interp_short_gaps` interpola apenas lacunas internas de até 30 minutos para glicose e até 10 minutos para outras séries. O padrão `glucose_source="consensus"` alinha Libre e Dexcom pela diferença mediana por participante e combina os sensores. A implementação está em `clean_participant`.
- **Alimentação:** `normalize_meal_type` consolida variantes de lanche em `snack`. Valores acima dos tetos de `MEAL_VALUE_CAPS` — por refeição: 2.500 kcal, 300 g carboidratos, 200 g proteína, 200 g gordura e 100 g fibra — viram ausentes e são imputados pela mediana do mesmo tipo de refeição do participante, com fallback para a mediana das refeições desse participante. Linhas sem refeição recebem zero nos nutrientes.
- **Amount Consumed:** o campo é limitado a 0–100; porém, `scale_by_consumed` é falso por padrão e o pipeline não o ativa. Assim, os macros não são ajustados pela porção consumida na execução atual.
- **Atividade:** METs da fonte são divididos por 10. Onde não há série utilizável de METs, o código estima METs a partir de `cal_activity` e de uma estimativa de kcal por MET. HR, METs e calorias de atividade recebem interpolação de lacunas curtas.
- **Bio:** `load_bio` identifica o participante, transforma campos de gênero e etnia, calcula `homa_ir` quando há dados e trata alguns valores laboratoriais documentados como erro. A variável `a1c` é convertida se ultrapassar 20, conforme o código.

### Features produzidas e separação

`BEHAVIOR_FEATURES` e `GLUCOSE_FEATURES` estão em `preprocessing.py`. As comportamentais são totais diários (`cal_total`, `carbs_total`, `protein_total`, `fat_total`, `fiber_total`), contagens (`n_meals`, `n_snacks`), valores por tipo de refeição (`breakfast_*`, `lunch_*`, `dinner_*`, `snack_*`), horários de refeições (`*_hour`) e atividade (`hr_mean`, `mets_mean`, `active_min`, `cal_activity_sum`). As features glicêmicas são `gl_mean`, `gl_std`, `gl_min`, `gl_max`, `gl_cv`, `tir`, `tar`, `tbr`.

- `split_input_eval` separa D1–D6 de D7–D9.
- `build_wide_dataset` produz uma linha por participante elegível: resumo de D1–D6, glicose média de cada dia D1–D6, perfil bio, comportamentos de D7–D9 e alvo `target_d9_gl_mean`. Também cria `target_d9_tir` e `target_d9_gl_max`.
- `build_day_level_dataset` produz exemplos diários: comportamento do dia *t*, comportamento e glicose do dia *t−1*, bio e alvo `target_gl_mean`. Não filtra elegibilidade ao gerar o CSV completo; a filtragem para matrizes ocorre pelos IDs dos splits.

As saídas observadas têm 43 linhas em `dataset_wide.csv` e 378 em `dataset_day_level.csv`; as matrizes `wide` usam 25/9/9 linhas por participante, e as matrizes `day_level`, 212/77/77 linhas por dia. Os splits de participantes são treino 25, validação 9 e teste 9. As saídas incluem `preprocessor.pkl`, `X_*` escalados e `y_*` em unidades originais.

## 3. Auditoria da rede neural

A implementação está em `model.py`; o fluxo de treino e avaliação está em `notebooks/03_rede_neural.ipynb`.

- `MLPRegressor` é uma MLP totalmente conectada: camadas ocultas configuráveis, cada uma com `Linear`, ReLU e Dropout, e uma camada de saída linear.
- A configuração salva em `models/day_level_mlp.json` informa **95 features, uma camada oculta de 32 neurônios e dropout 0,3**. O notebook seleciona essa configuração; os defaults de `model.py` são diferentes.
- `train_model` usa Adam, `MSELoss`, aprendizado `1e-3`, `weight_decay=1e-2`, até 600 épocas e early stopping com paciência 40 no notebook. O alvo é padronizado usando média e desvio do treino e é devolvido em mg/dL pela rede.
- `evaluate` calcula MAE, RMSE e R² em unidades originais. O notebook compara também com a previsão constante pela média de treino.
- A separação é por **participante**, estratificada por `group_a1c`, por meio de `split_participants`. O modelo day-level treina em exemplos de dias desses participantes, não em 212 sujeitos independentes.
- `save_model` e `load_model` salvam pesos `.pt` e configuração `.json`. O artefato disponível é o modelo **day-level**; não há um `wide_mlp` salvo.

**Resultados não confirmados:** o notebook tem células sem execução e sem outputs registrados. Portanto, não há métricas de validação/teste ou histórico de treino persistidos para comprovar o desempenho do artefato salvo. A descrição de uma busca em grade não contém, no repositório, todas as combinações testadas.

## 4. Interface disponível para integração

Existe uma função de previsão: `model.predict(model, df_novo, prep, clip=None)`, em `model.py`.

- **Entrada:** um `MLPRegressor`; um `pandas.DataFrame` com features em valores originais, não escalados; um pré-processador carregado com `preprocessing.load_preprocessor`; e `clip` opcional.
- **Transformação:** chama `prep.transform(df_novo, clip=clip)`, que aplica imputação e escalonamento ajustados no treino. O `clip` opcional limita features escaladas; o exemplo do notebook usa `clip=5`, mas não é o padrão.
- **Retorno:** `numpy.ndarray`, um valor previsto por linha, em mg/dL. A função aceita múltiplas linhas e pode avaliar vários candidatos em lote.
- **Hipóteses aceitas:** o `predict` em si não sabe o que são D1–D6 nem aceita um objeto “plano genético”. Recebe linhas com as colunas originais esperadas pelo pré-processador. Não existe função que construa automaticamente essas linhas a partir de histórico e cromossomo.

**Limitação central para a Etapa 3:** o modelo salvo é day-level e estima glicose do dia *t* dadas as features comportamentais de *t* e as comportamentais/glicêmicas de *t−1*. A previsão para D8/D9 requer features do dia anterior; além disso, a rede prevê apenas `gl_mean`, não todo o conjunto de estatísticas glicêmicas anteriores. Logo, o modelo atual não fornece sozinho uma previsão coerente de D9 para um plano hipotético completo D7–D9.

A formulação `wide` é mais direta para o objetivo do projeto: recebe histórico D1–D6 e comportamentos planejados D7–D9 e prediz diretamente `target_d9_gl_mean`. O pipeline já gera os dados e o pré-processador correspondentes, mas **não há um modelo wide treinado/salvo**. A rede genérica aceita 148 features, então a opção compatível é treinar e avaliar essa formulação antes da integração genética.

## 5. Variáveis disponíveis para os cromossomos

### Variáveis, unidades e limites observados

As unidades são descritas em `data/DataDictionary_CGMacros-00X.csv`; atividade e refeições também são resumidas em `preprocessing.py`.

| Feature | Unidade / interpretação | Intervalo observado em D7–D9 |
|---|---|---:|
| `cal_total` | kcal/dia | 585–5.206 |
| `carbs_total`, `protein_total`, `fat_total`, `fiber_total` | g/dia | 40–515; 22–276; 17–244; 3–68 |
| `n_meals`, `n_snacks` | contagens/dia | 1–9; 0–6 |
| `breakfast_calories` | kcal/dia para o tipo de refeição | 0–902 |
| `lunch_calories` | kcal/dia para o tipo de refeição | 0–1.110 |
| `dinner_calories` | kcal/dia para o tipo de refeição | 0–3.470 |
| `snack_calories` | kcal/dia, soma dos lanches | 0–1.423 |
| `*_carbs`, `*_protein`, `*_fat`, `*_fiber` | g/dia por tipo de refeição | variam por tipo; por exemplo, carboidratos em jantar 0–332 |
| `breakfast_hour`, `lunch_hour`, `dinner_hour` | hora decimal desde meia-noite | 5,0–11,7; 2,3–17,7; 13,7–22,4 |
| `hr_mean` | bpm | 59,6–106,2 |
| `mets_mean` | METs | 1,0–2,7 |
| `active_min` | minutos/dia estimados com METs ≥ 3 | 0–582 |
| `cal_activity_sum` | kcal/dia estimadas | 1.190–4.362 |

Esses intervalos são **observações no CSV processado**, agregadas sobre D7–D9; não são limites clínicos, limites recomendados nem limites do algoritmo. Alguns extremos, como horário de almoço às 2,3 h ou jantar com calorias elevadas, devem ser tratados como observações a investigar, não como planos válidos.

### O que pode e não pode ser variado

As features candidatas estão em `BEHAVIOR_FEATURES`; porém o modelo efetivamente recebe somente as colunas em `feature_columns.json`.

Na formulação wide, 22 colunas são descartadas por serem constantes no conjunto de treino: features de café da manhã e almoço em dias específicos, parte do histórico e `eth_other`. Por exemplo, para D7 e D9 muitas macros detalhadas de café da manhã e almoço não chegam diretamente ao modelo, embora totais diários e algumas outras features permaneçam. Consulte `data/processed/model_ready/wide/feature_columns.json` e `data/processed/model_ready/wide/dropped_features.json`. No day-level, há 95 features e `eth_other` é a única coluna descartada em treino, conforme `data/processed/model_ready/day_level/dropped_features.json`.

Não devem ser genes modificáveis:

- Perfil bio do participante (`age`, `gender_male`, `bmi`, `a1c`, lipídios etc.) e histórico D1–D6: são dados fixos de entrada.
- Glicose futura, `target_d9_gl_mean` e alvos auxiliares: não são comportamentos e não podem entrar como gene ou feature de previsão.
- `hr_mean`, `mets_mean` e `cal_activity_sum` são medidas/estimativas do wearable, não ações independentes. `active_min` é derivado do limiar de METs. Alterá-los independentemente pode produzir combinações fisicamente incoerentes.
- `cal_total` e os totais de nutrientes dependem das features por refeição; `n_meals` e `n_snacks` dependem das refeições/lanche representadas. Não é adequado mutar totais e componentes como se fossem variáveis independentes.

Os tetos `MEAL_VALUE_CAPS` são regras de limpeza de valores suspeitos por refeição, **não** limites de recomendação para genes. O código não define restrições nutricionais, relação caloria/macros, ordem entre refeições ou regras de segurança clínica. Essas restrições precisariam ser definidas explicitamente e validadas fora da rede.

## 6. Problemas, riscos e limitações encontrados

### Confirmado no código ou nas saídas

1. **Desencontro entre modelo atual e alvo da recomendação:** há um modelo day-level salvo, mas o objetivo é a glicose do D9 após um plano de três dias. A composição de entrada day-level não oferece as previsões intermediárias necessárias para avaliar esse plano.
2. **Poucos participantes:** o dataset processado tem 43 elegíveis; o teste contém 9 participantes. As 212 linhas day-level de treino são medidas repetidas de apenas 25 participantes, não 212 observações independentes.
3. **Features constantes no wide:** 22 colunas foram removidas, reduzindo quais componentes comportamentais o modelo pode distinguir em dias específicos.
4. **Não há métricas registradas:** a presença de pesos salvos não comprova desempenho. Outputs do notebook não foram persistidos.
5. **`predict` não valida semanticamente o DataFrame:** o pré-processador reindexa para as colunas esperadas. Se faltarem features, podem virar valores ausentes e ser imputadas pela mediana; colunas extras são ignoradas. A camada de recomendação deverá validar formato e cobertura de colunas antes de prever.
6. **Ajuste de escala day-level:** o pré-processador é ajustado só em participantes de treino, mas inclui as linhas disponíveis desses participantes, inclusive dias posteriores. Isso não mistura participantes nem usa validação/teste no ajuste, mas a escala reflete dias futuros dos participantes de treino.
7. **Validação do ambiente incompleta:** `tools/check_outputs.py` encontrou os arquivos e verificações de split, alvo e features passaram, mas não conseguiu carregar `preprocessor.pkl` porque o ambiente não tem `scikit-learn`. `tests/test_model.py` também não pôde rodar porque falta PyTorch. As duas dependências estão listadas em `requirements.txt`; não foram instalados pacotes.

### Sem vazamento observado, com ressalvas

`split_participants` separa por participante; as verificações de `tools/check_outputs.py` confirmaram conjuntos disjuntos e IDs corretos nas matrizes. Não foi encontrada evidência de participantes divididos entre treino, validação e teste.

O pré-processador aplica imputação e scaler ajustados nos IDs de treino. O alvo wide é `target_d9_gl_mean`; o verificador o recalculou da série de minutos de D9 e confirmou correspondência. Nas features wide, D7–D9 entram como **comportamentos**, não glicemia futura; as features de glicose desses dias e os alvos são excluídos.

### Riscos que exigem investigação adicional

- A rede pode produzir números para valores fora da distribuição de treino, mas isso não significa que saiba prever intervenções inéditas. O clip de features em ±5 não transforma combinações irreais em exemplos válidos nem fornece garantia de extrapolação.
- O modelo foi treinado em dados observacionais. Minimizar sua previsão não demonstra causalmente que o plano reduzirá glicose; a busca pode explorar erros do modelo.
- A quantidade de participantes, os dados repetidos e o teste de nove pessoas limitam a confiança em métricas e recomendações.
- Os registros de refeições incompletos e macros corrigidos em alguns participantes são fontes de incerteza; o verificador sinaliza casos a revisar.
- As escolhas de genes e restrições clínicas não estão implementadas no repositório e não podem ser inferidas apenas de intervalos observados.

## 7. Proposta técnica para a Etapa 3

### `genetic_algorithm.py`

Recomenda-se um cromossomo que represente **um plano conjunto de D7, D8 e D9**, com representação explícita por dia. O espaço deve ser menor que “todas as features como genes”: há somente 43 sujeitos wide e muitas features redundantes.

Uma interface conceitual compatível seria:

```text
optimize_plan(
    evaluate_candidates,   # recebe N linhas wide originais; devolve N previsões D9 em mg/dL
    bounds,                # limites empíricos/configurados por gene; não clínicos por padrão
    baseline_plan,
    population_size,
    generations,
    mutation_rate,
    seed,
) -> GeneticAlgorithmResult
```

O cromossomo pode conter um subconjunto definido de valores comportamentais por dia. A codificação deve manter coerência: definir genes primários e derivar totais, contagens e métricas redundantes, em vez de mutá-los separadamente. No relatório, registrar como as restrições de refeição e atividade foram definidas e quais features são descartadas no modelo escolhido.

Componentes propostos:

- População inicial: amostragem dentro dos limites e relações definidas; incluir o cenário de referência.
- Fitness: minimizar a glicose D9 prevista, com rejeição ou penalidade explícita para cromossomos inválidos.
- Seleção: torneio ou outro método configurável; preservar elitismo para não perder o melhor candidato.
- Crossover: para genes contínuos, recombinação por gene ou blend; para contagens inteiras, operador que preserve inteiros.
- Mutação: perturbação contínua limitada aos bounds e mutação discreta para contagens, seguida de validação/reparação explícita.
- Parada: número máximo de gerações e/ou ausência de melhora por um número configurável de gerações.
- Histórico: por geração, melhor/média fitness, dispersão, diversidade e contagem de violações; registrar seed e parâmetros.

### `recommendation.py`

Para a meta atual, o caminho preferível é **treinar primeiro a MLP wide**, que prevê diretamente `target_d9_gl_mean`. A camada de recomendação precisaria montar uma linha wide válida para cada cromossomo, com histórico e perfil fixos e plano D7–D9 substituído.

Interface conceitual:

```text
recommend(
    history_d1_d6,         # seis registros diários, incluindo features glicêmicas históricas
    participant_profile,   # bio fixo
    model,
    preprocessor,
    ga_config,
) -> RecommendationResult
```

A função/helper de montagem deverá:

1. Validar que o histórico contém D1–D6 e as colunas necessárias.
2. Calcular o resumo histórico da mesma forma que `build_wide_dataset`.
3. Fixar as features bio.
4. Inserir comportamentos hipotéticos D7–D9 na nomenclatura wide.
5. Gerar uma linha DataFrame por candidato, verificando as features exigidas pelo preprocessor.
6. Usar `model.predict(model, candidates, prep, clip=...)` em lote.
7. Comparar o melhor plano com um baseline claramente definido — por exemplo, repetir o comportamento médio do histórico D1–D6. Não usar os comportamentos/glicose observados de D7–D9 como baseline prospectivo.
8. Retornar plano diário, previsão estimada, previsão do baseline, diferença, histórico do GA e diagnósticos de restrições.

A rede atual day-level poderia ser mantida para estimativas de um dia com comportamento do dia anterior conhecido. Para otimizar a cadeia D7–D9, seria necessário ampliar o modelo para prever as estatísticas glicêmicas requeridas nos dias futuros ou mudar para a formulação wide direta.

## 8. Proposta técnica para o CGMacros AI Lab

| Recurso | Situação / dependências |
|---|---|
| Qualidade dos dados | Parcialmente disponível em `tools/check_outputs.py` e `tests/test_preprocessing.py`. Pode ampliar cobertura e produzir relatório estruturado. |
| Validação de entrada/saída da rede | Depende de adicionar testes para número/nomes/ordem de features, valores finitos, quantidade de previsões e unidade/escala do retorno. |
| Integridade de cromossomos e operadores | Depende da implementação da Etapa 3; testar bounds, tipos, determinismo por seed e preservação de invariantes. |
| Violações de limites | Depende de definir e documentar bounds. Os intervalos observados atuais não são limites clínicos. |
| Consistência das recomendações | Depende de regras para refeições, totais, horários e atividade, além da montagem do cenário de referência. |
| Comparação entre execuções | Depende de registrar seeds, parâmetros, melhor fitness e diversidade por execução. |
| Evolução do fitness | O `TrainResult` guarda histórico da MLP em memória; o notebook plota a curva. Para o GA, é necessário registro por geração e persistência. |
| Relatórios automáticos | Depende da definição de formato e metadados. Uma saída JSON/CSV com dados, modelo, seed, métricas e violações é suficiente para começar. |

Mais demonstrativos academicamente: comparação com baseline, separação por participante, validação em teste não usado para ajustar GA, repetição do algoritmo com múltiplas seeds, gráficos de convergência e registro de violações. Também é importante apresentar a diferença entre **redução prevista pelo modelo** e **efeito clínico comprovado**; os dados atuais não demonstram causalidade.

## 9. Arquivos que precisarão ser criados ou modificados

- Criar `genetic_algorithm.py`.
- Criar `recommendation.py`.
- Criar testes focados, por exemplo, `tests/test_genetic_algorithm.py` e `tests/test_recommendation.py`.
- Para o caminho recomendado, configurar e executar `notebooks/03_rede_neural.ipynb` com `TABLE = "wide"` e avaliar/salvar o modelo wide; a execução deverá produzir `models/wide_mlp.pt` e `models/wide_mlp.json`.
- Se o AI Lab for separado, criar um módulo próprio de validação/relatórios ou ampliar `tools/check_outputs.py`. Não é necessário alterar a Etapa 1 para começar o GA, mas a função que monta entradas wide deve reproduzir fielmente as transformações atuais.

A interface existente em `model.py` e o pré-processador em `preprocessing.py` podem ser reutilizados. Não foi identificada necessidade comprovada de alterar esses módulos antes de tentar a integração wide; isso dependerá dos testes de ponta a ponta.

## 10. Ordem recomendada de implementação

1. Escolher e documentar a formulação para o GA: recomendação D9 direta via wide é a opção mais alinhada ao objetivo.
2. Definir variáveis primárias, derivadas e limites; separar intervalos observados de restrições justificadas.
3. Treinar a MLP wide, registrar MAE/RMSE/R² de validação e teste e comparar com baseline; manter o teste fora das decisões de tuning.
4. Implementar e testar a montagem de uma linha wide a partir de histórico + plano, conferindo nomes e ordem contra `feature_columns.json`.
5. Implementar o GA com avaliador injetável; testar operadores e restrições sem depender inicialmente da MLP.
6. Integrar `recommendation.py` e comparar plano otimizado com baseline, deixando explícito que as previsões são estimativas do modelo.
7. Acrescentar ao AI Lab testes automatizados, execução com múltiplas seeds, histórico de gerações e relatório estruturado.
8. Fazer validação final end-to-end e revisar limites, extrapolação e linguagem de recomendação para não apresentar o resultado como orientação clínica.

**Conclusão:** a Etapa 1 já disponibiliza variáveis e matrizes para as duas formulações. A Etapa 2 tem uma MLP treinável, um modelo day-level salvo e uma função de previsão genérica. A principal pendência para a Etapa 3 é alinhar a interface do modelo com a previsão direta do D9 para planos D7–D9: a formulação wide e seu pré-processador existem, mas o artefato wide ainda precisa ser treinado e avaliado.

---

## Registro histórico — implementação inicial da Etapa 3 e AI Lab

**Data da atualização:** 2026-11-30. Esta seção registra a implementação inicial após a auditoria. A representação genética baseada em multiplicadores descrita abaixo foi posteriormente substituída pela busca de trajetórias comportamentais observadas no treino; consulte a auditoria final ao fim deste documento para o estado vigente.

> **Resultados históricos, substituídos pela auditoria final:** esta execução inicial reportou MLP wide com melhor época 64, teste MAE 18,95 mg/dL, RMSE 23,95 mg/dL e R² 0,421; a demonstração estimou baseline 104,74 mg/dL e candidato 83,83 mg/dL (diferença −20,92 mg/dL). Esses números foram preservados para rastreabilidade e não devem ser citados como os resultados finais.

### Implementado

- `genetic_algorithm.py`: GA genérico e independente de PyTorch, com genes contínuos/inteiros, população com baseline, seleção por torneio, crossover, mutação, elitismo, seed, parada por paciência e histórico por geração. O avaliador é injetável e recebe os cromossomos em lote.
- `recommendation.py`: monta as features wide usando as mesmas regras de referência completa D1–D6, perfil bio fixo e comportamentos gerados para D7–D9; valida compatibilidade com as features/preprocessador; prevê candidatos em lote; devolve baseline, melhor plano, previsão, mudança prevista e limitações.
- Representação genética da primeira versão (histórica): multiplicadores de porção por refeição (0,5–1,5, **limite computacional de busca, não clínico**) e contagem inteira de lanches. Essa estratégia foi substituída; não representa o cromossomo atualmente usado pela demonstração.
- `ai_lab/validation.py`, `ai_lab/tests/test_ai_lab.py` e `ai_lab/run_tests.py`: validadores e testes automáticos; o relatório não marca aprovação se o conjunto de testes não rodar ou falhar. O experimento do AI Lab é explicitamente sintético e está separado da avaliação real do modelo.
- `ai_lab/train_wide_model.py`: treino reprodutível da MLP wide usando os splits existentes e avaliação em validação/teste mais baseline de média de treino.
- `run_demo.py`: demonstração com participante do split de teste por padrão, histórico D1–D6, modelo wide, plano, comparação, gráfico de fitness e JSON. A seleção do plano usa previsões do modelo; não usa resultados D7–D9 do participante na busca.
- [requirements.txt](./requirements.txt): adicionada dependência de teste `pytest>=7.0`.

### Treinamento da MLP wide — resultados históricos da execução inicial

Treino executado com 148 features, splits por participante (25 treino, 9 validação, 9 teste), seed 42, uma camada oculta de 32, dropout 0,3, Adam (`lr=0,001`), `weight_decay=0,01`, early stopping. Melhor época: 64. O conjunto de teste não foi usado para tuning.

| Métrica | Validação MLP | Validação baseline | Teste MLP | Teste baseline |
|---|---:|---:|---:|---:|
| MAE (mg/dL) | 5,49 | 16,18 | 18,95 | 28,73 |
| RMSE (mg/dL) | 7,21 | 21,83 | 23,95 | 33,07 |
| R² | 0,889 | -0,015 | 0,421 | -0,104 |

Os resultados são as métricas reais da execução registrada em [models/wide_mlp_metrics.json](./models/wide_mlp_metrics.json). O erro de teste é substancialmente maior que o de validação e o teste contém somente nove participantes; portanto, o resultado não deve ser interpretado como evidência clínica ou de generalização robusta. O modelo e sua arquitetura estão em [models/wide_mlp.pt](./models/wide_mlp.pt) e [models/wide_mlp.json](./models/wide_mlp.json).

### Testes e demonstração — resultados históricos da execução inicial

- AI Lab: **13 aprovados, 0 reprovados, 0 ignorados** naquela execução. O experimento sintético do GA, seed 42: baseline fitness 1,28; melhor fitness `0,000003486`; média da última geração `0,010268`; 0 soluções com avaliação inválida. Estes são apenas resultados do objetivo quadrático sintético. O relatório JSON foi atualizado por execuções posteriores.
- Testes legados de rede neural e pré-processamento: ambos imprimiram `TODOS OS TESTES PASSARAM`.
- Verificador das saídas processadas: **42 OK, 0 erros, 3 avisos**. Os avisos são os já observados: valores atípicos de features em validação/teste, macros corrigidos em IDs 16/19 e poucas refeições em IDs 32/42.
- Compilação sintática dos módulos novos: concluída sem erro.
- Demonstração integrada executada para participante 6 (split de teste), usando somente D1–D6 como histórico. Baseline previsto: **104,74 mg/dL**; melhor candidato previsto: **83,83 mg/dL**; diferença prevista: **−20,92 mg/dL**. Este é um resultado histórico do modelo/otimizador, **não** a glicose observada nem uma redução clínica demonstrada. Seu relatório JSON foi substituído por execuções posteriores; estes números não foram usados como resultados atuais.

### Comandos

Executar da raiz do projeto:

```bash
PYTHONPATH=. .venv/bin/python -m ai_lab.train_wide_model
PYTHONPATH=. .venv/bin/python -m ai_lab.run_tests
PYTHONPATH=. .venv/bin/python run_demo.py
PYTHONPATH=. .venv/bin/python tests/test_model.py
PYTHONPATH=. .venv/bin/python tests/test_preprocessing.py
PYTHONPATH=. .venv/bin/python tools/check_outputs.py
```

O ambiente original era gerenciado pelo sistema e não permitia instalação global via `pip`. As dependências ausentes foram instaladas em `.venv`, incluindo PyTorch CPU-only; o código e a lista de dependências foram mantidos fora dessa instalação, exceto a inclusão de pytest em `requirements.txt`.

### Limitações ainda abertas

- O algoritmo otimiza uma estimativa de rede com desempenho de teste limitado; uma busca genética pode explorar falhas do preditor. A diferença exibida não mede um efeito real.
- Por ausência de relação validada entre plano de exercício e variáveis do wearable, as features de atividade ficam fixas no histórico. O protótipo otimiza composição/porções agregadas e contagem de lanches, não uma prescrição de exercício.
- Multiplicadores de porção são limites computacionais para restringir a busca perto da referência histórica, não recomendações médicas. As quantidades agregadas não definem alimentos específicos.
- Foram preservadas as limitações de features wide descartadas como constantes no treino. O sistema não deve ser usado para orientar tratamento ou substituir avaliação clínica.

### Verificação da execução inicial — registro histórico

Após as últimas alterações, executei novamente `PYTHONPATH=/home/bruno/GLUCOAI .venv/bin/python -m ai_lab.run_tests`: **13 testes passaram em 28,37 s**, sem falhas ou testes ignorados. O comando atualizou [ai_lab/report.json](./ai_lab/report.json) com o estado final. `git diff --check` também terminou sem erros.

## Auditoria de integração anterior — resultados históricos (2026-11-30)

Esta execução ocorreu antes da aplicação do filtro de suporte OOD descrito na última seção. A previsão positiva e o plano abaixo foram posteriormente invalidados: a auditoria de robustez mostrou que os candidatos extrapolavam os intervalos observados no treino. Não os interprete como recomendação atual.

### Esquema wide e compatibilidade da MLP

- `preprocessing.get_feature_columns()` encontra **170 colunas numéricas candidatas** no dataset wide. O pré-processador, ajustado somente no treino, descarta **22 constantes** e mantém **148 features**; não descarta colunas totalmente ausentes.
- `X_train`, `X_valid`, `X_test`, `feature_columns.json` e `preprocessor.feature_cols` têm 148 colunas na mesma ordem. `models/wide_mlp.json`, `MLPRegressor.n_features` e a primeira camada `Linear.in_features` também são 148.
- Reconstruí as features do participante 6 a partir do histórico D1–D6 e dos comportamentos observados D7–D9 apenas como teste de paridade do montador: todas as 148 features do `build_wide_dataset()` original coincidiram, sem diferenças. Essa comparação não foi usada para escolher a recomendação.

### Problemas encontrados e corrigidos

- A inferência aplicava clipping em ±5, embora treino e métricas usassem as matrizes padronizadas sem esse corte. Ao remover o clipping isoladamente, a demonstração expôs uma extrapolação da MLP com previsão negativa; a busca estava explorando uma saída inválida do preditor.
- Para manter o tratamento de extremos coerente, o treino wide foi repetido aplicando o clipping de ±5 às matrizes de treino, validação e teste; o valor passou a ser registrado em `models/wide_mlp.json` e `models/wide_mlp_metrics.json`. A inferência carrega esse valor e aplica o mesmo corte. O treino não foi alterado para day-level.
- O gráfico da recomendação agora usa a série de fitness salva no mesmo `demo_report.json`, permitindo conferir os 30 pontos registrados com o gráfico da execução.

### Resultados históricos daquela execução — não são resultados de recomendação válidos

- MLP wide (148 features; 25 participantes treino, 9 validação e 9 teste; seed 42; melhor época 58): teste MAE **17,18 mg/dL**, RMSE **21,69 mg/dL**, R² **0,525**. Baseline de média do treino no teste: MAE **28,73 mg/dL**, RMSE **33,07 mg/dL**, R² **−0,104**. Teste não usado para tuning.
- Demonstração prospectiva, participante 6, usando somente D1–D6 para formar o histórico: baseline estimado **105,49 mg/dL**, melhor candidato **80,56 mg/dL**, diferença prevista **−24,93 mg/dL**. A auditoria posterior invalidou essa busca por OOD; a diferença não demonstra efeito clínico ou causal.
- AI Lab: **13 aprovados, 0 reprovados, 0 ignorados**. O experimento genético do relatório é sintético e separado dos artefatos da MLP e da demonstração real/model-based.
- `tests/test_model.py` e `tests/test_preprocessing.py`: ambos imprimiram `TODOS OS TESTES PASSARAM`. `tools/check_outputs.py`: **42 OK, 0 erros, 3 avisos** (extremos em validação/teste, macros corrigidos e possível sub-registro de refeições).
- `git diff --check` terminou sem erro; `.venv/` e caches Python estão ignorados. Não foi criado commit.

O gráfico da busca histórica foi preservado em [ai_lab/fitness_history_ood_historical.png](./ai_lab/fitness_history_ood_historical.png), e os resultados das seeds em [ai_lab/historical_seed_runs.json](./ai_lab/historical_seed_runs.json). Os JSONs operacionais de relatório foram atualizados pela validação mais recente; os pesos e métricas persistidos estão em [models/wide_mlp.json](./models/wide_mlp.json) e [models/wide_mlp_metrics.json](./models/wide_mlp_metrics.json).

## Auditoria de robustez e suporte OOD — execução anterior (resultados substituídos)

Os resultados desta seção descrevem a execução anterior da auditoria. A seção final deste documento registra a validação atual, incluindo correções adicionais no bloqueio de contexto fixo e na conversão dos diagnósticos para unidades originais.

### Proteções implementadas

- `ai_lab.validation.feature_support_violations()` compara as features não fixas de cada candidato com os mínimos e máximos empíricos calculados exclusivamente dos participantes de treino, antes do clipping. Isso é uma regra de rejeição computacional, não um limite clínico nem uma garantia de suporte multivariado.
- `recommendation.recommend()` não atribui fitness a candidatos fora do suporte, com previsão não finita, negativa ou fora do intervalo de alvo observado no treino. Se todos forem inválidos, lança `NoValidRecommendationError`; se o baseline não for válido, não retorna comparação.
- O GA levanta `NoValidCandidatesError` se todas as avaliações forem inválidas. O `run_demo.py` registra um relatório `blocked_no_supported_recommendation`, sem previsão ou plano fictício.
- `ai_lab/final_validation.py` repete a execução com seed fixa, valida as matrizes e a primeira camada, verifica a reprodução do pré-processador/clipping, compara a construção wide com `preprocessing.build_wide_dataset()` e executa testes e verificador de dados.
- A validação de paridade usa D7–D9 observados de um participante de treino somente para reconstruir/ comparar a feature wide de referência. Esses valores não são enviados ao otimizador. A demo de recomendação usa somente o histórico D1–D6 do participante demonstrativo.
- As execuções antigas das cinco seeds estão em [ai_lab/historical_seed_runs.json](./ai_lab/historical_seed_runs.json), explicitamente invalidadas: 900/900 candidatos por execução extrapolaram pelo menos um intervalo feature-wise do treino.

### Resultados executados

- AI Lab: **19 aprovados, 0 reprovados, 0 ignorados naquela execução anterior**.
- `tests/test_model.py`: `TODOS OS TESTES PASSARAM`.
- `tests/test_preprocessing.py`: `TODOS OS TESTES PASSARAM`.
- `tools/check_outputs.py`: **42 OK, 0 erros, 3 avisos**. Os avisos permanecem: valores extremos em validação/teste; macros corrigidos nos IDs 16 e 19; possível sub-registro de refeições nos IDs 32 e 42.
- Compatibilidade: **148/148** features na matriz, pré-processador, `MLPRegressor` e primeira camada; ordem das features compatível; matrizes de treino reproduzidas com clipping ±5; construção wide bate com o pipeline original; splits de participantes disjuntos; sem alvos ou glicose futura nas entradas.
- A MLP mantém as métricas reportadas na seção histórica de integração: MAE de teste 17,18 mg/dL, RMSE 21,69 mg/dL, R² 0,525; baseline de treino MAE 28,73 mg/dL. O teste não foi usado para tuning.
- Demonstração daquela execução anterior do participante 6, seed 42: status **bloqueado**, 300 avaliações rejeitadas por features fora do suporte, zero candidatos válidos e baseline inválido. A repetição da seed produziu o mesmo estado e diagnóstico. Não foi emitida previsão, plano ou gráfico novo naquela execução.
- Estado geral: validações técnicas passaram, mas a recomendação está **não aprovada/bloqueada por extrapolação**. Os antigos valores baseline 105,49, candidato 80,56 e diferença −24,93 mg/dL são históricos, não resultados atuais nem efeito clínico.

Relatório estruturado: [ai_lab/final_validation.json](./ai_lab/final_validation.json). Painel local: [ai_lab/dashboard.html](./ai_lab/dashboard.html). Os números e status do painel são lidos dos artefatos desta validação; nenhum serviço web externo é necessário.

### Comandos

```bash
PYTHONPATH=. .venv/bin/python -m ai_lab.final_validation
PYTHONPATH=. .venv/bin/python -m ai_lab.dashboard
```

## Auditoria final anterior de integração, suporte e interface — resultados históricos substituídos

**Esta seção descreve uma execução anterior**, cujo status foi `blocked_recommendation_ood`. O relatório operacional foi posteriormente atualizado; os resultados vigentes estão na seção final deste documento.

### Diagnóstico e correções desta auditoria

- **Reconstrução de unidades:** o `StandardScaler` foi ajustado sobre arrays e não expõe `feature_names_in_`. A versão anterior do painel podia exibir valores padronizados como se fossem unidades do dataset. `feature_support_diagnostics()` agora mapeia `scale_` e `mean_` pela ordem explícita `preprocessor.feature_cols`; se o mapeamento não for válido, a rotina falha explicitamente. Um teste sintético confirma a reconstrução de unidades.
- **Atribuição de genes:** horários futuros de refeição são fixos, não controlados por genes. A classificação de suporte agora os marca como `fixed_future_feature` e não associa genes de porção a eles.
- **Contexto fixo fora de suporte:** a versão anterior registrava features fixas fora da faixa do treino, mas ainda podia avaliar candidatos. Agora tanto as features geneticamente controladas quanto as features fixas do modelo precisam estar dentro do intervalo feature-wise do treino antes de uma previsão receber fitness. Um teste confirma que um contexto inválido bloqueia a chamada ao avaliador.
- Os testes sintéticos usam pelo menos três linhas de referência para que o diagnóstico leave-one-out tenha vizinhos válidos; isso corrige o fixture de teste sem alterar o conjunto de dados do projeto.

### Resultados daquela execução (históricos)

- **AI Lab:** 26 testes aprovados, 0 reprovados, 0 ignorados.
- **Validação integrada:** passou os experimentos e comandos registrados; compatibilidade `148/148`, primeira camada com 148 entradas, ordem das features correta, reprodução das matrizes do treino com pré-processador e clipping ±5, paridade wide confirmada e splits disjuntos (25/9/9). O teste não foi usado para tuning.
- **Métricas da MLP wide:** teste MAE 17,18 mg/dL, RMSE 21,69 mg/dL, R² 0,525; baseline de média de treino MAE 28,73 mg/dL.
- **Verificador de dados:** 42 OK, 0 erros e 3 avisos — features extremas em validação/teste; macros corrigidos nos participantes 16 e 19; possível sub-registro de refeições nos participantes 32 e 42.
- **Demonstração atual:** participante 6, seed 42, histórico limitado a D1–D6; 300 avaliações rejeitadas por features futuras fora do suporte e 300 também tinham contexto fixo fora do intervalo de treino. Zero avaliações válidas, baseline inválido e nenhuma previsão/plano produzido. A repetição da seed reproduziu o status e os diagnósticos. A função preditora não é chamada para candidatos reprovados pelo suporte.
- Exemplos das faixas reconstruídas em unidades do dataset:

| Feature | Intervalo observado no treino | Intervalo entre candidatos avaliados | Interpretação |
|---|---:|---:|---|
| `d7_protein_total` | 142–276 g | 60,49–130,52 g | Todo o intervalo de candidatos ficou abaixo do mínimo observado |
| `d7_lunch_fiber` | 12–13 g | 3,34–9,75 g | O máximo teórico dos genes não alcança o mínimo de treino |
| `d9_lunch_calories` | 725–735 kcal | 326,40–864,37 kcal | Busca muito ampla em relação à faixa estreita observada |
| `hist_hr_mean` | 67,76–99,40 bpm | 66,91 bpm (fixo) | Contexto do participante ligeiramente abaixo do mínimo observado |

- **Padrões observados:** 17 trajetórias completas D7–D9 foram identificadas entre participantes de treino. Elas passaram pela checagem feature-wise para o participante demonstrativo em uma análise exploratória, mas o baseline pessoal permaneceu sem suporte. Não se escolheu doador nem se apresentou essa análise como recomendação.
- A MLP recebeu zero candidatos do experimento bloqueado; portanto, contagens zero de previsões negativas/não finitas não são evidência de previsões válidas. A diferença histórica de −24,93 mg/dL e as demais seeds permanecem invalidadas por OOD.
- **Interface local:** os testes da API verificam participante do split de teste, histórico apenas D1–D6, bloqueio HTTP 409 sem previsão e negação de acesso a CSVs brutos. A página local exibe os relatórios, diagnóstico por feature e formulário de execução. Inicie com `PYTHONPATH=. .venv/bin/python -m ai_lab.web_app` e abra `http://127.0.0.1:8765/`.

### Conclusão daquela execução (histórica)

A integração MLP/pré-processador/GA/UI está executável e testada, mas o resultado atual **não está pronto para ser apresentado como recomendação individual válida**: o baseline, as features do plano e uma feature fixa do histórico estão fora do suporte empírico observado. A regra de intervalo min/max é um filtro conservador e univariado; a distância conjunta é apenas heurística, não uma garantia de distribuição. Nenhuma previsão ou diferença deve ser descrita como redução clínica, eficácia ou efeito causal.

O painel e JSONs correspondentes estão em [ai_lab/dashboard.html](./ai_lab/dashboard.html), [ai_lab/final_validation.json](./ai_lab/final_validation.json), [ai_lab/report.json](./ai_lab/report.json), [ai_lab/demo_report.json](./ai_lab/demo_report.json) e [ai_lab/pattern_support_report.json](./ai_lab/pattern_support_report.json). O comando de demonstração `run_demo.py` pode retornar código 3 quando bloqueia; isso é uma proteção intencional, não uma previsão omitida ou recomendação bem-sucedida.

## Auditoria final de robustez — execução validada

**Evidência:** execução final registrada em `ai_lab/final_validation.json`; status `passed`, `execution_checks_passed=true`. Essa aprovação é exclusivamente computacional. `recommendation_approved=true` significa que o participante 19 e seus candidatos passaram pelas validações empíricas definidas no projeto; não significa aprovação médica ou evidência de eficácia.

### Integridade temporal, dados e compatibilidade

- Foi identificado um vazamento temporal na preparação anterior: calibração de sensores, estimativa de METs, imputação de macros e interpolação podiam considerar informação posterior ao histórico D1–D6. A implementação atual restringe essas operações a D1–D6, registra `calibration_days=[1,2,3,4,5,6]` e `temporal_policy="calibrate, impute, and interpolate using D1-D6 only"` em `data/processed/config.json`, e regenera dados e modelo. Um teste de invariância temporal confirma que alterar observações posteriores não altera features históricas.
- Splits wide disjuntos por participante: 25 treino, 9 validação e 9 teste. As 148 features, sua ordem, a primeira camada da MLP e o pré-processador coincidem; a matriz de treino foi reproduzida pelo pré-processador e clipping ±5. Features-alvo e glicose de D7–D9 não são entradas do modelo. O teste não foi usado para tuning.
- A checagem de paridade do montador wide usa D7–D9 observados de um participante de treino somente para reconstruir e comparar o pipeline original; não alimenta a busca do participante demonstrativo. Para a seleção do participante 19, o relatório registra apenas o histórico D1–D6; D7–D9 observados desse participante não são consultados.
- As entradas do candidato são filtradas pelo suporte feature-wise do treino antes do clipping. Isso não prova suporte multivariado nem evita combinações incomuns. As previsões selecionadas foram finitas, não negativas e dentro da faixa-alvo observada no treino; não extrapolar em cada feature isolada não valida uma intervenção.

### MLP wide — métricas finais

O modelo foi treinado com 148 features, seed 42 e early stopping na validação (melhor época 55). Métricas do teste com nove participantes: **MAE 16,64 mg/dL; RMSE 20,90 mg/dL; R² 0,559**. A baseline de média do treino teve **MAE 28,73 mg/dL; RMSE 33,07 mg/dL; R² −0,104**. Na validação, MLP: MAE 4,60, RMSE 6,64, R² 0,906; baseline: MAE 16,18. O conjunto de teste não foi usado para ajuste ou escolha de hiperparâmetros.

### Demonstração e repetibilidade

A demonstração usa participante 19, do split de teste, e 23 trajetórias completas D7–D9 de participantes de treino que passaram pelas checagens de suporte e validação. O baseline comparativo é a trajetória de treino mais próxima por histórico e perfil disponível (participante 13), não o histórico pessoal ou um contrafactual. O mínimo enumerado é a trajetória do participante 12; a seed 42 do AG escolheu a trajetória do participante 15.

| Seed | Baseline previsto (mg/dL) | Melhor candidato (mg/dL) | Diferença prevista (mg/dL) | Fitness final | Gerações | Avaliações inválidas | Violações OOD do plano | Violações OOD do contexto |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 117,7313 | 105,2008 | −12,5305 | 105,2008 | 11 | 0 | 0 | 0 |
| 17 | 117,7313 | 105,2008 | −12,5305 | 105,2008 | 11 | 0 | 0 | 0 |
| 42 | 117,7313 | 107,0998 | −10,6315 | 107,0998 | 17 | 0 | 0 | 0 |
| 99 | 117,7313 | 105,2008 | −12,5305 | 105,2008 | 11 | 0 | 0 | 0 |
| 123 | 117,7313 | 105,2008 | −12,5305 | 105,2008 | 11 | 0 | 0 | 0 |

A repetição da seed 42 reproduziu exatamente previsões, plano, histórico de fitness e contagens de violações. Quatro seeds encontraram o candidato do participante 12 (105,20 mg/dL), enquanto a seed 42 encontrou o candidato do participante 15 (107,10 mg/dL). Todas pararam por paciência entre 11 e 17 gerações. A enumeração exaustiva das 23 trajetórias válidas confirmou 105,2008 mg/dL como mínimo da biblioteca; portanto, 4/5 seeds do AG alcançaram o mínimo exato. A variação mostra que a execução não é única neste pequeno espaço observado. As diferenças de −12,53 ou −10,63 mg/dL são diferenças entre **previsões**, não reduções reais, efeitos clínicos ou causais.

### Proveniência e cobertura sem cherry-picking

A validação reconstruiu os artefatos processados a partir de `data/raw/cgmacros-1.0.0/` e registrou `data_provenance.passed=true`: encontrou 45 CSVs de participantes; `participants.csv` contém 45 linhas, com 43 elegíveis. O modelo e as demonstrações CGMacros usam esses dados processados. `ai_lab/report.json` também registra, em separado, o experimento quadrático sintético que testa apenas a mecânica do GA; os fixtures sintéticos dos testes ficam em memória ou em diretórios temporários. O teste legado de pré-processamento chama `tools/make_synthetic_data.py` somente para gerar dados de teste em diretório temporário. Nenhuma dessas fontes sintéticas é usada para gerar o dataset processado, treinar a MLP ou produzir a demonstração.

A mesma configuração oficial (seed 42, população 30, até 30 gerações) foi aplicada aos 9 participantes de teste com apenas D1–D6. O participante 19 é o único que passou as regras atuais de suporte e tinha trajetórias candidatas válidas; essa é a razão explícita para usá-lo como exemplo, não uma alegação de representatividade. D7–D9 observados não foram usados na seleção.

| Participante | Status | Motivo do bloqueio / suporte | Referência prevista | Melhor prevista | Diferença prevista |
|---:|---|---|---:|---:|---:|
| 6 | Bloqueado | `hist_hr_mean` fora do suporte fixo | — | — | — |
| 10 | Bloqueado | `d7_breakfast_hour` fora do suporte | — | — | — |
| 19 | Suportado | 23 trajetórias de treino válidas | 117,7313 | 107,0998 | −10,6315 |
| 22 | Bloqueado | `age`, `bmi`, `hdl`, `triglycerides`, `vldl`, `weight_lb` fora do suporte | — | — | — |
| 30 | Bloqueado | `chol_hdl_ratio`, `hist_breakfast_calories`, `hist_breakfast_carbs`, `hist_breakfast_fat`, `hist_gl_std` fora do suporte | — | — | — |
| 32 | Bloqueado | Histórico sem `dinner_hour` utilizável | — | — | — |
| 39 | Bloqueado | `d3_gl_mean`, `hist_gl_std` fora do suporte | — | — | — |
| 45 | Bloqueado | `homa_ir`, `insulin` fora do suporte | — | — | — |
| 46 | Bloqueado | `cholesterol`, `d6_gl_mean`, `hist_gl_std`, `ldl`, `non_hdl` fora do suporte | — | — | — |

O relatório detalhado está em `ai_lab/test_coverage_report.json`. A enumeração e a comparação das cinco seeds estão em `ai_lab/final_validation.json`; a enumeração serve como verificação de qualidade, não como substituta do AG.

O relatório inclui a seed, IDs das trajetórias de treino, plano, histórico por geração, previsões, contagens de suporte e hashes dos artefatos. O gráfico `ai_lab/fitness_history.png` é produzido a partir do histórico da mesma execução. A validação verifica que o arquivo existe e que hash e `run_id` correspondem ao relatório, inclusive na repetição em arquivo temporário.

### Avisos de qualidade mantidos

`tools/check_outputs.py` terminou com **42 verificações OK, 3 avisos e 0 erros**:

1. Valores extremos (`|z| > 10`) em validação/teste: participante 27, `d7_snack_fiber=13`; participante 30, `hist_breakfast_calories=339.3` e `hist_breakfast_carbs=37`.
2. O aviso de correção de macros lista os participantes 16 e 19; nenhum deles excedeu três valores corrigidos.
3. Possível sub-registro de refeições: participante 32 com 20 refeições e participante 42 com 22.

Esses avisos permanecem limitações de qualidade; não foram removidos nem tratados como evidência de erro fatal.

### Correção surgida durante a validação integrada

A primeira tentativa da validação detectou que a demonstração falhava ao gravar um gráfico em diretório temporário: o código exigia que o caminho estivesse dentro do repositório. `run_demo.py` foi corrigido para registrar caminhos relativos quando internos e absolutos quando externos. A repetição integrada passou; também foram adicionados hash do gráfico e verificação de vínculo com o relatório.

### Comandos e resultados executados

Executados no ambiente virtual, na raiz do repositório:

| Comando | Resultado observado |
|---|---|
| `PYTHONPATH=. .venv/bin/python -m ai_lab.run_tests` | **30 passed**, 0 falhas, 0 ignorados |
| `PYTHONPATH=. .venv/bin/python tests/test_model.py` | `TODOS OS TESTES PASSARAM` |
| `PYTHONPATH=. .venv/bin/python tests/test_preprocessing.py` | `TODOS OS TESTES PASSARAM`; dataset sintético com 45 participantes |
| `PYTHONPATH=. .venv/bin/python tools/check_outputs.py` | **42 OK, 3 avisos, 0 erros** |
| `PYTHONPATH=. .venv/bin/python -m ai_lab.final_validation` | **Status `passed`**; proveniência, 9 participantes de teste, enumeração exaustiva, cinco seeds, repetição determinística, compatibilidade, testes e verificador passaram |
| `PYTHONPATH=. .venv/bin/python run_demo.py` | Demonstração participante 19/seed 42 concluída; referência 117,73, melhor previsão 107,10, diferença −10,63 mg/dL; relatório e gráfico gerados |
| `PYTHONPATH=. .venv/bin/python -m ai_lab.dashboard` | Painel HTML regenerado com cobertura, enumeração e os relatórios atuais |
| `git diff --check` | Executado após as edições documentais; sem erros de whitespace |

### Conclusão acadêmica

O projeto está **pronto para uma demonstração acadêmica do pipeline experimental** para o participante 19, com as limitações explicitadas. Não está pronto para ser descrito como recomendação clínica, eficácia ou efeito causal. Há apenas nove participantes no teste, o comparador é uma trajetória observacional de treino, os indivíduos sem suporte continuam bloqueados e a estabilidade em cinco seeds não substitui avaliação externa, validação prospectiva ou comparação exaustiva da biblioteca.
