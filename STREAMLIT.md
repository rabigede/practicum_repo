# Streamlit • справочник для ML

[Приложение целиком](ml/streamlit/app.py) · [API](https://docs.streamlit.io/develop/api-reference) · [Состояние](https://docs.streamlit.io/develop/concepts/architecture/session-state) · [Кэш](https://docs.streamlit.io/develop/concepts/architecture/caching)

## Минимальный app.py

```python
import streamlit as st
import pandas as pd
from io import BytesIO

st.set_page_config(page_title="Анализ", layout="wide")
st.title("Разведка данных")
f = st.sidebar.file_uploader("Таблица", type=["csv", "xlsx"])
if f is None:
    st.info("Загрузи таблицу")
    st.stop()
raw = f.getvalue()
df = (pd.read_excel(BytesIO(raw)) if f.name.lower().endswith(".xlsx")
      else pd.read_csv(BytesIO(raw), sep=None, engine="python"))
a,b = st.columns(2)
a.metric("Строки", len(df))
b.metric("Пропуски", int(df.isna().sum().sum()))
st.dataframe(df.head())
target = st.selectbox("Цель", df.columns)
st.bar_chart(df[target].value_counts().head(15))
st.download_button("Скачать", df.to_csv(index=False).encode("utf-8-sig"),
                   "data.csv", "text/csv")
```

Excel требует openpyxl. Запуск через `python -m streamlit run app.py`. Порт меняется ключом `--server.port 8502`. Ctrl+C останавливает сервер.

## Что происходит после клика

При взаимодействии с виджетом Streamlit обычно выполняет скрипт сверху вниз. Изменённое значение попадает в состояние, затем выполняется callback, затем основной код. У кнопки True только в прогоне клика. Модель, обученная внутри if st.button, исчезнет при следующем действии, если не сохранить её в состоянии. Новая вкладка браузера создаёт отдельную сессию. Перезагрузка может сбросить состояние.

```python
with st.form("training"):
    n = st.slider("Деревья", 10, 500, 100, step=10)
    depth = st.number_input("Глубина", 1, 50, 5)
    go = st.form_submit_button("Обучить")
if go:
    from sklearn.ensemble import RandomForestClassifier
    with st.spinner("Обучение"):
        st.session_state.model = RandomForestClassifier(
            n_estimators=n, max_depth=depth, random_state=42
        ).fit(X_train, y_train)
if "model" in st.session_state:
    st.write(st.session_state.model.predict(X_test)[:5])
```

Форма отправляет параметры вместе. При смене файла или целевой переменной сбрасывай модель либо сравнивай подпись данных и настроек, как в app.py. Не меняй значение ключа виджета после его создания в том же прогоне.

## Виджеты и вывод

| Задача | Выражение |
|---|---|
| Один вариант / несколько | st.radio("Задача", ["A","B"]), st.multiselect("Поля", df.columns) |
| Число, строка, дата | st.number_input("x", value=0.0), st.text_input("Имя"), st.date_input("Дата") |
| Флаг, диапазон | st.checkbox("Показать"), st.slider("Возраст", 0, 100, (18, 60)) |
| Одинаковые подписи | st.text_input("Поле", key=f"field_{i}") |
| Макет | left,right = st.columns([2,1]), st.sidebar, st.expander("Подробнее") |
| Вкладки | tab1,tab2 = st.tabs(["EDA","ML"]). По умолчанию вычисляются обе |
| Таблица, правки | st.dataframe(df), edited = st.data_editor(df, num_rows="dynamic") |
| Диаграммы | st.line_chart(df, x="date", y="sales"), st.scatter_chart(df,x="x",y="y") |
| Matplotlib, Plotly | st.pyplot(fig), st.plotly_chart(fig) |
| Сообщения | st.success("Готово"), st.warning("Проверь"), st.error("Ошибка"), st.stop() |
| Прогресс | bar = st.progress(0), затем bar.progress(50) |
| Обновление | st.rerun() после изменения состояния, избегай бесконечного цикла |
| Навигация | st.navigation([st.Page("eda.py"), st.Page("train.py")]).run() |

## Прогноз по одной строке

```python
# X_train — DataFrame, pipe уже обучен, категории заполнены
with st.form("one"):
    row = {}
    for c in X_train:
        s = X_train[c].dropna()
        if pd.api.types.is_numeric_dtype(s):
            row[c] = st.number_input(str(c), value=float(s.median()) if len(s) else 0.0)
        else:
            row[c] = st.selectbox(str(c), s.unique(), key="one_"+str(c))
    submit = st.form_submit_button("Прогноз")
if submit:
    x = pd.DataFrame([row], columns=X_train.columns)
    st.write(pipe.predict(x)[0])
    if hasattr(pipe, "predict_proba"):
        st.dataframe(pd.DataFrame(pipe.predict_proba(x), columns=pipe.classes_))
```

## Кэш и сохранение

```python
from pathlib import Path
import joblib

@st.cache_data(ttl=600)
def parse(raw, sep):
    return pd.read_csv(BytesIO(raw), sep=sep)

@st.cache_resource
def load_model(path, version):
    return joblib.load(path)  # только собственный проверенный файл

path = Path(__file__).resolve().parent / "pipeline.joblib"
if path.exists():
    model = load_model(path, path.stat().st_mtime_ns)
```

cache_data возвращает копию результата, подходит для таблиц. cache_resource разделяет объект между сессиями. Не переобучай общий объект на пользовательских данных. Для личной модели выбирай session_state. Ключ кэша зависит от кода и аргументов. parse.clear() сбрасывает конкретный кэш. Никогда не загружай joblib из публичного file_uploader.

## Деплой и диагностика

1. В [Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies) выбери GitHub, ветку main и ml/streamlit/app.py. Укажи Python 3.11. Зависимости в корневом requirements.txt. Ключи задавай через настройки Secrets и читай st.secrets["API_KEY"].
2. ModuleNotFoundError → проверь, что pip и streamlit запускаются одним Python. FileNotFoundError → проверь регистр имён Linux и Path(__file__). DuplicateWidgetID → задай уникальный key.
3. Одна колонка вместо таблицы → проверь ; и запятую. UnicodeDecodeError → попробуй cp1251. Пустое повторное чтение → getvalue() или seek(0). Новый класс признака → OneHotEncoder(handle_unknown="ignore").
4. Несовпадение признаков → подай исходный DataFrame в полный pipeline, проверь list(pipe.feature_names_in_). Не делай get_dummies отдельно на одной строке. При ошибке памяти исключи ID и длинный текст, ограничь число категорий.

