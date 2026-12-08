import joblib
import pandas as pd

# 저장된 모델 불러오기
model = joblib.load("calorie_model.joblib")

FEATURE_COLS = ["Gender", "Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"]

def get_user_base_info():
    print("\n--- 신체 및 운동 강도 입력 ---")
    gender_input = input("성별 (남성: 0 / 여성: 1): ").strip()
    gender = 1 if gender_input == "1" else 0
    age = float(input("나이 (세): "))
    height = float(input("키 (cm): "))
    weight = float(input("몸무게 (kg): "))
    heart_rate = float(input("평균 심박수 (bpm, 예: 105): "))
    body_temp = float(input("체온 (°C, 예: 40.2): "))
    return gender, age, height, weight, heart_rate, body_temp

def predict_calories(gender, age, height, weight, duration, heart_rate, body_temp):
    input_df = pd.DataFrame(
        [[gender, age, height, weight, duration, heart_rate, body_temp]],
        columns=FEATURE_COLS
    )
    return float(model.predict(input_df)[0])

# 기능 A: 예상 소모 칼로리 예측
def feature_a():
    print("\n[기능 A] 예상 소모 칼로리 계산")
    gender, age, height, weight, heart_rate, body_temp = get_user_base_info()
    duration = float(input("운동 시간 (분): "))
    cal = predict_calories(gender, age, height, weight, duration, heart_rate, body_temp)
    print(f"\n👉 예상 소모 칼로리는 약 {cal:.1f} kcal 입니다.")

# 기능 B: 목표 칼로리 달성을 위한 필요 운동 시간 계산
def feature_b():
    print("\n[기능 B] 목표 칼로리 달성 필요 운동 시간 계산")
    gender, age, height, weight, heart_rate, body_temp = get_user_base_info()
    target_cal = float(input("목표 소모 칼로리 (kcal): "))

    best_min = 1
    for m in range(1, 181):
        pred = predict_calories(gender, age, height, weight, m, heart_rate, body_temp)
        if pred >= target_cal:
            best_min = m
            break
    else:
        best_min = 180

    print(f"\n👉 목표({target_cal:.0f} kcal) 달성을 위해 현재 강도로 약 {best_min}분 운동이 필요합니다.")

# 기능 C: 분당 칼로리 소모 효율 및 운동 강도 피드백
def feature_c():
    print("\n[기능 C] 운동 효율 및 강도 피드백")
    gender, age, height, weight, heart_rate, body_temp = get_user_base_info()
    duration = float(input("운동 시간 (분): "))
    cal = predict_calories(gender, age, height, weight, duration, heart_rate, body_temp)
    cal_per_min = cal / max(duration, 1)

    if cal_per_min >= 8.0:
        level = "고강도 운동 (체지방 연소 및 심폐지구력 향상에 매우 효과적)"
    elif cal_per_min >= 5.0:
        level = "중강도 운동 (꾸준한 체중 관리에 적합한 균형 잡힌 강도)"
    else:
        level = "저강도 운동 (가벼운 유산소 및 회복 운동 수준)"

    print(f"\n👉 총 소모 칼로리: {cal:.1f} kcal (분당 {cal_per_min:.2f} kcal)")
    print(f"👉 강도 분석: {level}")

def main():
    while True:
        print("\n==========================================")
        print("  운동 데이터 기반 소모 칼로리 예측 서비스")
        print("==========================================")
        print("1. 예상 소모 칼로리 계산 (기능 A)")
        print("2. 목표 칼로리 달성 필요 운동 시간 계산 (기능 B)")
        print("3. 운동 효율 및 강도 피드백 (기능 C)")
        print("0. 종료")
        choice = input("원하는 기능 번호를 입력하세요: ").strip()

        if choice == "1":
            feature_a()
        elif choice == "2":
            feature_b()
        elif choice == "3":
            feature_c()
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("잘못된 입력입니다. 다시 선택해주세요.")

if __name__ == "__main__":
    main() 

    #Feature B: 

    #Feature C: