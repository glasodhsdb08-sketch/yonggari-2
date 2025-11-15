# train_model.py
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "school_bacteria_data.csv"
MODEL_PATH = BASE_DIR / "risk_model.pkl"
REPORT_DIR = BASE_DIR / "results"
REPORT_DIR.mkdir(exist_ok=True)

def load_csv_auto(path: Path) -> pd.DataFrame:
    for enc in ["utf-8", "utf-8-sig", "cp949", "euc-kr"]:
        try:
            print(f"📖 CSV 읽는 중... (encoding={enc})")
            df = pd.read_csv(path, encoding=enc)
            print(f"✅ CSV 로드 성공: {enc}")
            return df
        except UnicodeDecodeError:
            continue
    # 그래도 안 되면 구분자 자동 감지
    return pd.read_csv(path, encoding="cp949", sep=None, engine="python")

print("📦 데이터 로드:", CSV_PATH)
df = load_csv_auto(CSV_PATH)

required_cols = {
    "place_type",
    "people_level",
    "touch_level",
    "clean_level",
    "humidity_level",
    "colonies",
    "risk_label",
}
missing = required_cols - set(df.columns)
if missing:
    raise ValueError(f"CSV에 필요한 열이 없습니다: {missing}")

X = df[
    [
        "place_type",
        "people_level",
        "touch_level",
        "clean_level",
        "humidity_level",
        "colonies",
    ]
].copy()
y = df["risk_label"].astype(str)

numeric_cols = ["colonies"]
categorical_cols = [
    "place_type",
    "people_level",
    "touch_level",
    "clean_level",
    "humidity_level",
]

preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

clf = LogisticRegression(max_iter=1000, class_weight="balanced")

pipe = Pipeline(steps=[("prep", preprocess), ("model", clf)])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("🧠 모델 학습 중...")
pipe.fit(X_train, y_train)

print("🧪 테스트 성능:")
y_pred = pipe.predict(X_test)
report = classification_report(y_test, y_pred, digits=4)
print(report)

(REPORT_DIR / "report.txt").write_text(report, encoding="utf-8")
joblib.dump(pipe, MODEL_PATH)

print("✅ 모델 저장 완료:", MODEL_PATH)
print("📄 리포트 저장 완료:", REPORT_DIR / "report.txt")
