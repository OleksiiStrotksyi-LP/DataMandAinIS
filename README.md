# DataMandAinIS

Лабораторні роботи та курсовий проєкт з дисципліни **DataMandAinIS**.

**Автор:** Олексій Строцький (AI32)

---

## Зміст

| Робота | Тема | Дані | Інструменти |
|---|---|---|---|
| [Лабораторна 1](DataMandAinIS_lab1.ipynb) | Перевірка двох змінних на нормальність трьома методами; перетворення даних для наближення до нормального розподілу | [Boston Housing](https://www.kaggle.com/datasets/abhijithudayakumar/the-boston-housing-dataset) | pandas, SciPy, seaborn |
| [Лабораторна 2](DataMandAinIS_lab2.ipynb) | Формулювання та перевірка статистичної гіпотези щодо середнього «рівня щастя» у світі | [World Happiness 2015–2024](https://www.kaggle.com/datasets/yadiraespinoza/world-happiness-2015-2024) | pandas, SciPy |
| [Лабораторна 3](DataMandAinIS_lab3.ipynb) | Імітаційне моделювання системи масового обслуговування (кінотеатр: касири, швейцари, офіціанти); підбір кількості персоналу для заданого часу очікування | Симуляція | SimPy |
| [Проєкт O3](Project%20O3%20(ozon)/) | Прогнозування рівня приземного озону (O₃) у Каліфорнії | Open-Meteo API | scikit-learn, XGBoost, statsmodels, Prophet, TensorFlow |

До кожної лабораторної є звіт у форматі `.docx`.

---

## Проєкт O3: прогнозування рівня озону

Погодинний прогноз концентрації приземного озону для чотирьох локацій Лос-Анджелеса та околиць, що представляють різні типи місцевості:

| Локація | Тип |
|---|---|
| Santa Monica | Узбережжя |
| Downtown LA | Місто |
| Riverside | Долина |
| San Bernardino Mts | Гори |

### Дані

Дані зібрано з [Open-Meteo](https://open-meteo.com/) (Historical Weather API та Air Quality API), період: серпень 2022 – травень 2026.

| Файл | Як отримано | Рядків | Ознаки |
|---|---|---|---|
| `Datasets/Ozon_Kalifornia.csv` | `Code/ETL_O3.ipynb` | 132 888 | температура, сонячна радіація, вітер, хмарність, опади, озон, лаг озону на 1 год |
| `Datasets/Ozon_Kalifornia_Enriched.csv` | `Code/ETL_O3_enriched.ipynb` | 115 900 | те саме + вологість, тиск, висота пограничного шару, лаг озону на 24 год |

### Моделі (`Code/project_code.ipynb`)

1. **Базові ML-моделі** з walk-forward валідацією: Linear Regression, Random Forest, XGBoost
2. **Класичні моделі часових рядів:** Exponential Smoothing (Holt-Winters), SARIMA, Prophet
3. **Рекурентні нейромережі (many-to-one):** SimpleRNN, GRU, LSTM
4. **Encoder–Decoder (seq2seq)** на LSTM для прогнозу послідовності
5. **Донавчання LSTM** на нових даних

Також є `eda.ows` — воркфлоу [Orange](https://orangedatamining.com/) для розвідувального аналізу даних.

Повний звіт: `Projet_predict_pollution_O3_level_by_Strotskyi_Oleksii_AI32.pdf` (і `.docx`).

---

## Структура репозиторію

```
DataMandAinIS/
├── DataMandAinIS_lab1.ipynb / .docx
├── DataMandAinIS_lab2.ipynb / .docx
├── DataMandAinIS_lab3.ipynb / .docx
└── Project O3 (ozon)/
    ├── Code/
    │   ├── ETL_O3.ipynb
    │   ├── ETL_O3_enriched.ipynb
    │   └── project_code.ipynb
    ├── Datasets/
    │   ├── Ozon_Kalifornia.csv
    │   └── Ozon_Kalifornia_Enriched.csv
    ├── eda.ows
    └── Projet_predict_pollution_O3_level_by_Strotskyi_Oleksii_AI32.pdf / .docx
```

---

## Запуск

Потрібен Python 3 та Jupyter (або VS Code / Google Colab).

```bash
# Лабораторні 1–3
pip install pandas numpy matplotlib seaborn scipy kagglehub simpy

# Проєкт O3
pip install pandas numpy matplotlib requests scikit-learn xgboost statsmodels prophet tensorflow tqdm
```

Датасети для лабораторних 1–2 завантажуються автоматично через `kagglehub`. Дані для проєкту вже лежать у `Project O3 (ozon)/Datasets/`, або їх можна зібрати заново, запустивши ETL-ноутбуки (API-ключ для Open-Meteo не потрібен).

---

## Ліцензія

[MIT](LICENSE)
