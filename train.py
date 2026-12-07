import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

# 1. 데이터 불러오기 및 병합
calories = pd.read_csv("calories.csv")
exercise = pd.read_csv("exercise.csv")
df = pd.concat([exercise, calories["Calories"]], axis=1)

# 2. 데이터 전처리 (User_ID 제거 및 Gender 수치형 변환)
df = df.drop(columns=["User_ID"])
df["Gender"] = df["Gender"].map({"male": 0, "female": 1})

X = df.drop(columns=["Calories"])
y = df["Calories"]

# 학습/테스트 데이터 분리 (8:2)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. 회귀 알고리즘 비교 학습
models = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
}

best_model = None
best_r2 = -1
best_name = ""

print("=== 모델별 성능 비교 ===")
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = root_mean_squared_error(y_test, preds)
    print(f"[{name}] R2(정확도): {r2:.4f} | MAE: {mae:.2f} | RMSE: {rmse:.2f}")

    if r2 > best_r2:
        best_r2 = r2
        best_model = model
        best_name = name

# 4. 최고 성능 모델 저장
joblib.dump(best_model, "calorie_model.joblib")
print(f"\n최종 선정 모델: {best_name} (R2 = {best_r2:.4f}) -> 'calorie_model.joblib' 저장 완료")