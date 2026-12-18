# Agent-Based Stock Market Simulator

Интерактивный симулятор биржевого рынка на основе **агент-ориентированного моделирования (Agent-Based Modeling, ABM)**. Модель воспроизводит рынок одного рискового актива (акции) и одной облигации, на котором взаимодействуют сотни дискретных трейдеров с индивидуальным капиталом, ограниченной рациональностью и сменными торговыми стратегиями.

Симулятор позволяет исследовать, как локальные правила поведения отдельных участников порождают макроскопические рыночные явления (эмерджентность): эндогенные пузыри, обвалы, кластеризацию волатильности, «толстые хвосты» распределения доходностей, а также реакцию рынка на фейковые новости, шоки процентных ставок и действия регулятора.

> **Статус проекта:** создается исследовательский прототип в **Jupyter Notebook** (Этап 2).

## Часть 1. Для пользователя

### О чём этот проект и зачем он нужен?

Классическая экономическая теория предполагает, что рынки всегда рациональны и мгновенно приходят к равновесию. На практике на биржах регулярно возникают спекулятивные пузыри, панические распродажи и затяжные отрывы цены от фундаментальной стоимости.

**Agent-Based Stock Market Simulator** — это интерактивная лаборатория, в которой вы выступаете в роли исследователя или финансового регулятора. С помощью панели управления вы задаёте состав участников рынка, поведенческие искажения, внешние шоки и регуляторные ограничения, а затем наблюдаете за реакцией рынка в реальном времени.

### Ключевые возможности

* **Дискретная популяция трейдеров (по умолчанию 300 агентов):** у каждого участника собственный портфель (акции и облигации), стартовый капитал, средняя цена входа, индивидуальное окно анализа и склонность к риску.

* **4 типа торговых стратегий:**

  * **Фундаменталисты (Value):** ориентируются на справедливую стоимость $p^*_t$ (с учётом лага отчётности, индивидуальной ошибки оценки и платы за анализ).

  * **Чартисты (Momentum):** следуют за рыночным трендом с учётом собственной истории прибылей/убытков (рост уверенности после удачных сделок) и асимметрии паники.

  * **Гибриды (60% Value / 40% Momentum):** комбинируют фундаментальный анализ и следование за трендом.

  * **Шумовики (Noise):** реагируют на информационный фон (новости и фейки) и случайные колебания настроений.

* **Интерактивная панель управления (6 вкладок, 30+ параметров):** удобная группировка ползунков в Jupyter Notebook с автоматическим пересчётом графиков.

* **Аналитика и визуализация:** 4 синхронизированных графика (динамика цены vs $p^*_t$, эволюция долей стратегий, среднее богатство по группам, гистограмма доходностей) и сводная таблица «стилизованных фактов» (годовая волатильность, эксцесс, автокорреляция доходностей, кластеризация волатильности, число маржин-коллов и банкротств, Sharpe Ratio и Max Drawdown по каждой стратегии).

### Управляемые параметры симуляции

| Вкладка панели | Параметры | Что регулируют | 
| ----- | ----- | ----- | 
| **1. Макро** | `T`, `n_agents`, `seed`, `market_lambda`, `noise_std`, `r_f_annual`, `bond_risk_std`, `p_star_vol` | Горизонт торгов, число агентов, ликвидность рынка, ставку и риск облигации, волатильность справедливой цены $p^*_t$ | 
| **2. Value** | `w_f_init`, `alpha_f`, `cost_f`, `info_lag_f`, `valuation_noise_f` | Начальная доля, агрессивность, цена анализа, лаг отчётности и разброс ошибок оценки $p^*_t$ у фундаменталистов | 
| **3. Momentum** | `w_c_init`, `w_h_init`, `alpha_c`, `g_chartist`, `lookback_c`, `history_sensitivity` | Начальные доли чартистов и гибридов, сила реакции на тренд, окно истории и влияние личного PnL на смелость | 
| **4. Психология** | `beta`, `switch_inertia`, `disposition_strength`, `panic_asymmetry`, `gamma_noise` | Стадность переключения стратегий, инерция, эффект диспозиции, асимметрия паники и реакция шумовиков на новости | 
| **5. Шоки** | `shock_type`, `shock_time`, `shock_magnitude`, `shock_decay` | Внешние триггеры: фейк (`fake_news`), истинная новость (`true_news`), скачок ставки (`rate_hike`), их сила и затухание | 
| **6. Регулятор** | `leverage_max`, `tobin_tax`, `short_ban`, `circuit_breaker`, `gamma_feedback` | Предел кредитного плеча (маржин-коллы), налог Тобина, запрет шортов, лимит дневного скачка цены и эффект дельта-хеджирования опционов | 

### Как запустить прототип (Jupyter Notebook)

1. Установите зависимости:

   ```
   pip install numpy scipy matplotlib ipywidgets
   
   ```

2. Откройте `notebooks/simulator.ipynb` в Jupyter Notebook / JupyterLab и выполните все ячейки последовательно (`Run All`).

3. Меняйте параметры на 6 вкладках панели управления — графики и таблица метрик обновляются автоматически после отпускания ползунка.

## Часть 2. Для разработчика

### Архитектура и паттерн `Strategy`

Ядро симуляции написано на чистом Python (без жёсткой привязки логики шага к `NumPy`/`SciPy`) для последующего прямого переноса на **JavaScript (ES6+ Modules)** и запуска в браузере без серверной части.

Для поддержки эволюционного переключения агентов между типами без пересоздания объектов применён паттерн **Strategy**: класс `Agent` хранит портфель и компактную личную историю ($O(1)$ по памяти), а расчёт целевой доли акций делегирует сменному объекту `Strategy`.

### UML-диаграмма классов (PlantUML)

```
@startuml
skinparam classAttributeIconSize 0

class SimConfig {
  +T: int
  +n_agents: int
  +seed: int
  +market_lambda: float
  +r_f_annual: float
  +beta: float
  +shock_type: str
  +tobin_tax: float
  +short_ban: bool
  +leverage_max: float
  ... (30+ параметров)
}

class MarketState {
  +price: float
  +bond_price: float
  +p_star: float
  +r_f_annual: float
  +sentiment: float
  +price_history: List<float>
  +p_star_history: List<float>
  +rng: Random
}

abstract class Strategy {
  +name: str
  +{abstract} target_weight(agent: Agent, market: MarketState, cfg: SimConfig): float
  +step_cost(cfg: SimConfig): float
}

class FundamentalistStrategy {
  +target_weight(...)
  +step_cost(...)
}

class ChartistStrategy {
  +target_weight(...)
}

class HybridStrategy {
  -_f: FundamentalistStrategy
  -_c: ChartistStrategy
  +target_weight(...)
  +step_cost(...)
}

class NoiseStrategy {
  +target_weight(...)
}

class Agent {
  +id: int
  +strategy_name: str
  +strategy: Strategy
  +shares: float
  +bonds: float
  +avg_entry_price: float
  +lookback: int
  +valuation_bias: float
  +risk_factor: float
  +ewma_pnl: float
  +bankrupt: bool
  +wealth(price: float, bond_price: float): float
  +update_performance(price: float, bond_price: float, cfg: SimConfig): float
  +compute_order(market: MarketState, cfg: SimConfig): Tuple<float, bool>
  +execute_trade(delta_shares: float, price: float, bond_price: float, tobin_tax: float): void
}

class MarketSimulation {
  +cfg: SimConfig
  +market: MarketState
  +agents: List<Agent>
  +history: Dict<str, list>
  -_create_agents(init_price: float): List<Agent>
  -_apply_shocks(t: int): void
  -_evolve_strategies(group_returns: Dict): void
  -_record_group_stats(): void
  +run(): Dict<str, list>
}

Strategy <|-- FundamentalistStrategy
Strategy <|-- ChartistStrategy
Strategy <|-- HybridStrategy
Strategy <|-- NoiseStrategy

HybridStrategy *-- FundamentalistStrategy
HybridStrategy *-- ChartistStrategy

Agent o--> Strategy : использует / переключает
MarketSimulation *-- SimConfig
MarketSimulation *-- MarketState
MarketSimulation *-- "*" Agent
@enduml

```

### Математическая модель

Модель объединяет подход гетерогенных агентов с эволюционным выбором **Brock & Hommes (1997, 1998)**, ценообразование через рыночный дисбаланс **Farmer & Joshi (2002)** и поведенческие/факторные механизмы из работ **Asness, Frazzini, Israel & Moskowitz (2014, 2015)**.

1. **Портфель и богатство агента** $i$**:**
   

   $$
   W_{i,t} = q_{i,t} p_t + b_{i,t} B_t
   $$

   
   где $q_{i,t}$ — количество акций, $b_{i,t}$ — объём облигаций, $B_t$ — цена облигации, обновляемая на каждом шаге с учётом дневной ставки $r_f / 252$ и собственного шума $\sigma_B$.

2. **Целевая доля капитала в акциях** $u_{i,t}$**:**

   * *Фундаменталист:* $u_{F,i,t} = w_{\text{base}}(r_f) + \alpha_F \rho_i \frac{\hat{p}^*_{i,t - L_F} - p_t}{p_t}$, где $\hat{p}^*_{i}$ учитывает индивидуальную ошибку оценки и лаг отчётности $L_F$.

   * *Чартист:* $u_{C,i,t} = w_{\text{base}}(r_f) + \alpha_C \rho_i c_{i,t} \tanh\big(g \cdot M_{i,t}\big)$, где $M_{i,t}$ — доходность за индивидуальное окно $L_i$ (с коэффициентом асимметрии паники при $M_{i,t} < 0$), а $c_{i,t} = 1 + \kappa \tanh(50 \cdot H_{i,t})$ — уверенность на основе экспоненциально сглаженной личной доходности $H_{i,t}$.

   * *Гибрид:* $u_{H,i,t} = 0.6 \, u_{F,i,t} + 0.4 \, u_{C,i,t}$.

   * *Шумовик:* $u_{N,i,t} = w_{\text{base}}(r_f) + \gamma S_t + \eta_{i,t}$.

3. **Ограничения и поведенческие фильтры:**

   * При превышении плеча $\vert{}q_{i,t}\vert{} p_t / W_{i,t} > L_{\max}$ срабатывает принудительная ликвидация (маржин-колл).

   * При `short_ban = True` целевая доля ограничивается снизу нулём ($u_{i,t} \ge 0$).

   * Эффект диспозиции замедляет продажу в убытке относительно `avg_entry_price` и ускоряет фиксацию прибыли.

   * Налог Тобина $\tau$ вводит порог минимальной сделки и снижает ликвидность рынка: $\lambda_{\text{eff}} = \lambda (1 + 15\tau)$.

4. **Экспоненциальный клиринг цены:**
   

   $$
   r_t = \lambda_{\text{eff}} \frac{\sum_i \Delta q_{i,t} p_t}{\sum_i W_{i,t}} + \Gamma r_{t-1} + \epsilon_t, \qquad p_{t+1} = p_t \exp(r_t)
   $$

   
   где $\Gamma$ — коэффициент дельта-хеджирования опционов (`gamma_feedback`), а $r_t$ ограничивается порогом `circuit_breaker` (если включён).

5. **Эволюционное переключение стратегий (Softmax / Logit):**
   Агенты из групп $F, C, H$ с вероятностью $(1 - \text{inertia})$ пересматривают стратегию по распределению:
   

   $$
   P(k) = 0.05 + 0.85 \cdot \frac{\exp(\beta \bar{r}_{k,t})}{\sum_{j \in \{F,C,H\}} \exp(\beta \bar{r}_{j,t})}
   $$

   
   Нижний порог $5\%$ предотвращает необратимое вымирание стратегий.

### Технологический стек и план развития (Roadmap)

* **Этап 1 (Готово):** постановка задачи, выбор трека «Симулятор», обзор литературы.

* **Этап 2 (Текущий):** Python 3.11+, `NumPy`, `SciPy`, `Matplotlib`, `ipywidgets`, `Jupyter Notebook` — дискретное ядро, 6-вкладочная панель управления, проверка стилизованных фактов.

  * *Ближайшие доработки:* добавление кнопок-пресетов сценариев, построение фазовых диаграмм и тепловых карт (Монте-Карло) для аналитического отчёта.

* **Этап 3 (Планируется):** перенос ядра на **JavaScript (ES6+ Modules)**, создание локального MVP веб-приложения в стиле финансового терминала (Dark Mode, `Chart.js` / `Lightweight Charts`, режимы `Play / Pause / Step`).

* **Этап 4 (Планируется):** деплой веб-приложения, финальный аналитический отчёт в PDF, журнал использования ИИ и видеопрезентация.

### Структура репозитория

```
agent-based-stock-market-simulator/
├── notebooks/
│   └── simulator.ipynb     # Интерактивный прототип модели (Jupyter Notebook)
├── scripts/                # Вспомогательные скрипты и ранние прототипы
├── web/                    # Веб-приложение (HTML, CSS, JS) [to be continued]
├── docs/                   # Аналитический отчёт (PDF) и материалы [to be continued]
└── README.md               # Документация проекта

```

### Научные источники (References)

1. Brock, W. A., & Hommes, C. H. (1997). *A rational route to randomness.* Econometrica, 65(5), 1059–1095.

2. Brock, W. A., & Hommes, C. H. (1998). *Heterogeneous beliefs and routes to chaos in a financial market.* Journal of Economic Dynamics and Control, 22(8–9), 1235–1274.

3. Farmer, J. D., & Joshi, S. (2002). *The price dynamics of common trading strategies.* Journal of Economic Dynamics and Control, 26(9–10), 1499–1538.

4. Hommes, C. (2013). *Behavioral Rationality and Heterogeneous Expectations in Complex Economic Systems.* Cambridge University Press.

5. Asness, C., Frazzini, A., Israel, R., & Moskowitz, T. (2014). *Fact, Fiction, and Momentum Investing.* The Journal of Portfolio Management, 40(5), 75–92.

6. Asness, C., Frazzini, A., Israel, R., & Moskowitz, T. (2015). *Fact, Fiction, and Value Investing.* The Journal of Portfolio Management, 42(1), 34–52.
