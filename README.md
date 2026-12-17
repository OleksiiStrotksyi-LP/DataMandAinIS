<div align="center">

# 📊 DataMandAinIS

**Лабораторні роботи та курсовий проєкт з аналізу даних і машинного навчання**

*Олексій Строцький · AI32*

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Orange](https://img.shields.io/badge/Orange-Data%20Mining-F28C28)
![License](https://img.shields.io/badge/license-MIT-2EA44F)

</div>

---

## 📑 Зміст

- [🌫️ Проєкт O3: прогнозування рівня озону](#️-проєкт-o3-прогнозування-рівня-озону)
  - [🏆 Головний результат](#-головний-результат)
  - [🗺️ Постановка задачі](#️-постановка-задачі)
  - [🗃️ Дані](#️-дані)
  - [🧠 Фінальна модель](#-фінальна-модель-lstm-seq2seq--continuous-fine-tuning)
  - [📈 Результати](#-результати)
  - [💡 Висновки](#-висновки)
- [🧪 Лабораторні роботи](#-лабораторні-роботи)
- [🗂️ Структура репозиторію](#️-структура-репозиторію)
- [🚀 Запуск](#-запуск)

---

## 🌫️ Проєкт O3: прогнозування рівня озону

Погодинний прогноз концентрації **приземного озону (O₃)** на **24 години наперед** для чотирьох географічно різних зон Лос-Анджелеса та околиць.

### 🏆 Головний результат

> [!IMPORTANT]
> Фінальна модель **LSTM Seq2Seq + Continuous Fine-Tuning** перевершила всі інші підходи. При цьому вона прогнозує всю добу **лише за минулими даними, без жодних майбутніх метеоданих**. Класичні ML-моделі (XGBoost, лінійна регресія) отримували на вхід погоду для кожної прогнозованої години.

<div align="center">

| R² (тест) | WMAPE (тест) | RMSE (тест) | Горизонт |
|:---:|:---:|:---:|:---:|
| **0.82** | **20.20 %** | **15.85** мкг/м³ | **24 год** |
| ▲ +0.20 до baseline | ▼ −3.88 п.п. до baseline | | без майбутніх коваріат |

<sub>Тестова вибірка 2025 – травень 2026, середнє по 4 зонах. Baseline — Seasonal Naive (значення 24 год тому).</sub>

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/model_comparison_dark.png">
  <img alt="Порівняння моделей прогнозу озону: фінальна LSTM Seq2Seq + Fine-Tuning має найвищий R² 0.82 і найнижчий WMAPE 20.20%" src="assets/model_comparison_light.png">
</picture>

### 🗺️ Постановка задачі

Озон утворюється фотохімічно, тому його рівень має чітку добову та сезонну циклічність і сильно залежить від місцевості. У Каліфорнії піки сягають **591 мкг/м³** при порозі безпеки 120 мкг/м³, тож точний прогноз має практичну цінність.

| Зона | Локація | Особливість |
|---|---|---|
| 🏙️ **Urban** | Downtown LA | Ефект титрування: вночі вихлопні гази «з'їдають» озон майже до нуля |
| 🌾 **Valley** | Riverside | Чиста фотохімічна добова динаміка |
| ⛰️ **Mountains** | San Bernardino Mts (Big Bear Lake) | Стабільно високий озон цілодобово |
| 🌊 **Coast** | Santa Monica | Вплив морського бризу |

**Методологія оцінювання:**
- хронологічне розбиття: навчання до 2025 року, тест — **2025 – травень 2026**;
- **walk-forward validation** (без «підглядання в майбутнє»);
- головна метрика — **WMAPE**, допоміжні — **R²** та **RMSE**.

### 🗃️ Дані

Погодинні дані зібрано через відкритий [Open-Meteo API](https://open-meteo.com/) (Historical Weather + Air Quality), період **серпень 2022 – травень 2026**.

| Датасет | ETL-скрипт | Рядків | Ознаки |
|---|---|---:|---|
| [`Ozon_Kalifornia.csv`](Project%20O3%20%28ozon%29/Datasets/Ozon_Kalifornia.csv) | [`ETL_O3.ipynb`](Project%20O3%20%28ozon%29/Code/ETL_O3.ipynb) | 132 888 | температура, сонячна радіація, вітер, хмарність, опади, озон, лаг 1 год |
| [`Ozon_Kalifornia_Enriched.csv`](Project%20O3%20%28ozon%29/Datasets/Ozon_Kalifornia_Enriched.csv) | [`ETL_O3_enriched.ipynb`](Project%20O3%20%28ozon%29/Code/ETL_O3_enriched.ipynb) | 115 900 | \+ вологість, тиск, висота пограничного шару атмосфери, лаг 24 год |

Розвідувальний аналіз зроблено в [Orange](https://orangedatamining.com/) ([`eda.ows`](Project%20O3%20%28ozon%29/eda.ows)). Він підтвердив ефект титрування в містах, вищий рівень озону в горах і сільській місцевості, а також показав, що ключові лагові предиктори — це значення **1, 2 та 24 години** тому.

### 🧠 Фінальна модель: LSTM Seq2Seq + Continuous Fine-Tuning

**Архітектура Encoder–Decoder.** Модель «читає» останні 7 діб і генерує одразу всю 24-годинну криву озону:

```mermaid
flowchart LR
    A["📥 Вхід<br/>168 год × 15 ознак"] --> B["Encoder<br/>LSTM 256"]
    B --> C["RepeatVector<br/>× 24"]
    C --> D["Decoder<br/>LSTM 256"]
    D --> E["TimeDistributed<br/>Dense 1"]
    E --> F["📤 Прогноз<br/>озону на 24 год"]
```

**Безперервне донавчання.** Модель адаптується до зсуву даних (data drift) так, як це робилося б у реальній експлуатації:

```mermaid
flowchart LR
    T["🎓 Базове навчання<br/>дані до 2025"] --> P["🔮 Прогноз<br/>на наступні 7 діб"]
    P --> M["📏 Оцінка на<br/>реальних даних"]
    M --> FT["🔁 Донавчання<br/>5 епох на цьому тижні"]
    FT --> P
```

| Параметр | Значення |
|---|---|
| Вхідне вікно | 168 год (7 діб) |
| Ознаки (15) | озон, температура, вологість, тиск, висота пограничного шару, сонячна радіація, швидкість вітру, хмарність, опади, sin/cos години, sin/cos дня року, sin/cos напрямку вітру |
| Вихід | 24 погодинні значення озону |
| Оптимізатор / втрати | Nadam / MSE, MinMax-нормалізація |
| Базове навчання | до 300 епох, early stopping (patience 50), валідація — останні 1/8 тренувальних даних |
| Донавчання | кожні 7 діб, 5 епох, batch 64 |

### 📈 Результати

#### Фінальна модель за зонами (тестова вибірка)

| Зона | WMAPE | RMSE | R² |
|---|---:|---:|---:|
| 🏙️ Urban | 26.60 % | 15.72 | 0.82 |
| 🌾 Valley | **17.02 %** | 17.77 | **0.87** |
| ⛰️ Mountains | **10.73 %** | 14.27 | 0.78 |
| 🌊 Coast | 26.43 % | 15.64 | 0.82 |
| **Середнє** | **20.20 %** | **15.85** | **0.82** |

<p align="center">
  <img src="assets/final_model_forecast_coast.png" alt="Прогноз фінальної моделі на 7 діб для узбережжя: прогноз майже повторює фактичну добову криву озону" width="100%">
  <br>
  <sub>Приклад роботи фінальної моделі: прогноз озону на тиждень (3-й тиждень 2025 року, узбережжя).</sub>
</p>

#### Усі моделі (тестова вибірка, середнє по 4 зонах)

| Модель | Тип | Майбутні метеодані | WMAPE | RMSE | R² |
|---|:---:|:---:|---:|---:|---:|
| Seasonal Naive (lag 24 год) — *baseline* | евристика | — | 24.08 % | 17.57 | 0.62 |
| Linear Regression (погода + лаг) | ML | так | 24.31 % | 16.44 | 0.67 |
| Cyclical Linear Regression | ML | так | 24.34 % | 16.20 | 0.68 |
| Random Forest + Detrending | ML | так | 25.28 % | 18.06 | 0.62 |
| Enriched Linear Regression | ML | так | 22.89 % | 15.36 | 0.71 |
| XGBoost (enriched, 3 ітерації тюнінгу) | ML | так | 20.68 % | **15.12** | 0.73 |
| LSTM Seq2Seq, статична* | DL | **ні** | 23.41 % | 18.35 | 0.76 |
| 🏆 **LSTM Seq2Seq + Fine-Tuning** | DL | **ні** | **20.20 %** | 15.85 | **0.82** |

<sub>* Без донавчання; значення агреговані з результатів Encoder–Decoder за зонами.</sub>

#### Порівняння з базовим дослідженням

Відправною точкою проєкту було дослідження [Kaniowska (2026)](https://av.tib.eu/media/72798): прогноз озону в Берліні за допомогою Random Forest.

| | Kaniowska (2026), Берлін | **Цей проєкт**, Каліфорнія |
|---|:---:|:---:|
| Модель | Random Forest | LSTM Seq2Seq + Fine-Tuning |
| R² (тест) | 0.78 | **0.82** |
| Майбутні метеодані на вході | так | **ні** |
| Валідаційна вибірка | немає | є (12.5 %) |
| Схема тестування | 80 / 20 | walk-forward + донавчання |
| Адаптація до data drift | немає | кожні 7 діб |

<sub>RMSE у Берліні ≈ 9 мкг/м³, але концентрації озону там значно нижчі, ніж у Каліфорнії, тому абсолютні похибки напряму не порівнюються.</sub>

<details>
<summary><b>🔬 Детальні результати проміжних моделей</b></summary>

<br>

**Базові моделі (walk-forward, тест, середнє по 4 зонах)**

| Модель | WMAPE | RMSE | R² | Діагноз |
|---|---:|---:|---:|---|
| Seasonal Naive (lag 24 год) | 24.08 % | 17.57 | 0.62 | baseline |
| Univariate AR (лаги 24, 48, 72) | 24.74 % | 16.63 | 0.67 | underfitting |
| Holt-Winters Exp. Smoothing | 39.05 % | 24.90 | 0.28 | overfitting |
| Simple LR (погода + лаг) | 24.31 % | 16.44 | 0.67 | underfitting |
| Cyclical LR (погода + час + лаг) | 24.34 % | 16.20 | 0.68 | underfitting |
| Random Forest + Detrending | 25.28 % | 18.06 | 0.62 | underfitting |

**Моделі лише на історії озону (Urban)**

| Модель | Налаштування | WMAPE | RMSE | R² |
|---|---|---:|---:|---:|
| SARIMA (найкраща з 8 конфігурацій) | (24,0,0), вікно 7 діб | 34.56 % | 15.46 | −0.33 |
| Prophet | горизонт 1 доба | 40.18 % | 16.29 | 0.42 |

**XGBoost (enriched, фінальна ітерація, тест)**

| Зона | WMAPE | RMSE | R² |
|---|---:|---:|---:|
| Urban | 27.50 % | 14.84 | 0.76 |
| Valley | 17.86 % | 17.31 | 0.79 |
| Mountains | 10.72 % | 13.84 | 0.59 |
| Coast | 26.65 % | 14.47 | 0.77 |
| **Середнє** | **20.68 %** | **15.12** | **0.73** |

**Рекурентні мережі many-to-one (Urban, тест)**

| Модель | WMAPE | RMSE | R² |
|---|---:|---:|---:|
| SimpleRNN | 39.44 % | 21.85 | 0.64 |
| GRU | 33.42 % | 19.57 | 0.71 |
| LSTM | 36.62 % | 21.43 | 0.66 |

**Encoder–Decoder без донавчання: GRU vs LSTM (тест)**

| Зона | GRU WMAPE | GRU R² | LSTM WMAPE | LSTM R² |
|---|---:|---:|---:|---:|
| Urban | **30.69 %** | **0.76** | 34.08 % | 0.68 |
| Valley | 21.98 % | 0.76 | **19.28 %** | **0.82** |
| Mountains | 12.04 % | 0.73 | **11.42 %** | **0.75** |
| Coast | 29.87 % | 0.77 | **28.86 %** | **0.78** |

LSTM виграла у 3 з 4 зон, тому саме її обрано для фінальної моделі з донавчанням.

</details>

### 💡 Висновки

- **«Вчора о цій же годині» — дуже сильний baseline.** Озон має велику інерцію, і Seasonal Naive дає R² 0.62. Random Forest + Detrending (аналог моделі з базового дослідження) не зміг його перевершити.
- **Збагачення ознак працює.** Вологість, тиск і висота пограничного шару поліпшили всі моделі, найбільше — для гірської зони.
- **XGBoost — найкращий серед класичних ML** (WMAPE 20.68 %), але йому потрібні майбутні метеодані, які в реальності самі є прогнозом із власною похибкою.
- **Seq2Seq LSTM з донавчанням — найкраща модель загалом** (R² 0.82) і працює лише на минулих даних. Донавчання кожні 7 діб знизило WMAPE у місті з 34.08 % до 26.60 %.
- **Низький WMAPE у горах (10.73 %) — частково особливість метрики:** озон там стабільно високий, тож знаменник великий. За R² гірська зона найскладніша (0.78).

**Що можна покращити далі:** додати NO₂, трафік і дані про пожежі як ознаки; Dropout між енкодером і декодером для міської зони; довше вікно (1–2 роки) з повним перенавчанням; тюнінг гіперпараметрів; Transformer-архітектури.

📄 Повний звіт (72 с.): [`Projet_predict_pollution_O3_level_by_Strotskyi_Oleksii_AI32.pdf`](Project%20O3%20%28ozon%29/Projet_predict_pollution_O3_level_by_Strotskyi_Oleksii_AI32.pdf)

---

## 🧪 Лабораторні роботи

| № | Тема | Дані | Інструменти |
|:---:|---|---|---|
| **1** | [Перевірка розподілу на нормальність](DataMandAinIS_lab1.ipynb): три методи перевірки для двох змінних і перетворення даних для наближення до нормального розподілу | [Boston Housing](https://www.kaggle.com/datasets/abhijithudayakumar/the-boston-housing-dataset) | pandas, SciPy, seaborn |
| **2** | [Перевірка статистичних гіпотез](DataMandAinIS_lab2.ipynb) щодо середнього «рівня щастя» у світі (шкала 0–10) | [World Happiness 2015–2024](https://www.kaggle.com/datasets/yadiraespinoza/world-happiness-2015-2024) | pandas, SciPy |
| **3** | [Імітаційне моделювання СМО](DataMandAinIS_lab3.ipynb): кінотеатр із касирами, швейцарами й офіціантами; підбір кількості персоналу, щоб середнє очікування було < 10 та < 5 хв | симуляція | SimPy |

До кожної лабораторної є звіт у форматі `.docx`.

---

## 🗂️ Структура репозиторію

```
DataMandAinIS/
├── 📓 DataMandAinIS_lab1.ipynb / .docx
├── 📓 DataMandAinIS_lab2.ipynb / .docx
├── 📓 DataMandAinIS_lab3.ipynb / .docx
├── 🖼️ assets/                         графіки для README
└── 🌫️ Project O3 (ozon)/
    ├── Code/
    │   ├── ETL_O3.ipynb               збір базового датасету
    │   ├── ETL_O3_enriched.ipynb      збір розширеного датасету
    │   └── project_code.ipynb         усі моделі: від baseline до LSTM
    ├── Datasets/
    │   ├── Ozon_Kalifornia.csv
    │   └── Ozon_Kalifornia_Enriched.csv
    ├── eda.ows                        EDA в Orange
    └── Projet_predict_pollution_O3_level_by_Strotskyi_Oleksii_AI32.pdf / .docx
```

---

## 🚀 Запуск

```bash
git clone https://github.com/OleksiiStrotksyi-LP/DataMandAinIS.git
cd DataMandAinIS

# Лабораторні 1–3
pip install pandas numpy matplotlib seaborn scipy kagglehub simpy

# Проєкт O3
pip install pandas numpy matplotlib requests scikit-learn xgboost statsmodels prophet tensorflow tqdm
```

- Датасети для лабораторних 1–2 завантажуються автоматично через `kagglehub`.
- Дані для проєкту вже лежать у `Project O3 (ozon)/Datasets/`. Їх можна зібрати заново ETL-ноутбуками (ключ API для Open-Meteo не потрібен).
- Нейромережі краще навчати на GPU (наприклад, у Google Colab).
- Для `eda.ows` потрібен Orange 3.40 з додатком **Timeseries** (*Options → Add-ons… → Timeseries*).

---

<div align="center">

Ліцензія: [MIT](LICENSE)

</div>
