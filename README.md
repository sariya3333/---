# 전기차 효율 예측 프로젝트

세 가지 기능을 제공합니다.

- 충전 시간 예측
- 충전 비용 계산
- 주행 가능 거리 예측

## 원시 데이터 수집

`data/raw/ev_population.csv`는 워싱턴 주 공개 데이터 포털의 전기차 등록 데이터입니다.

- 출처: https://data.wa.gov/Resource/f6w7-q2d2
- API: https://data.wa.gov/resource/f6w7-q2d2.csv
- 수집 시점: 2026-12-01
- 원시 행 수: 50,000행

현재 공개 데이터에는 개별 충전 세션과 배터리 용량이 없으므로, 공개 차종 등록 데이터를 기반으로 충전 세션 변수를 명시적 규칙으로 생성합니다. 따라서 충전 시간·충전 비용·주행 거리 타깃은 실제 측정값이 아니라 가공된 시뮬레이션 타깃입니다.

## 처리 과정

1. 원시 데이터에서 순수 전기차(BEV)만 선택
2. 전기 주행거리와 차종 규칙으로 배터리 용량 추정
3. 충전, 기상, 주행, 비용 변수를 난수 기반으로 생성
4. 충전 시간·충전 비용·주행 거리 레이블 계산
5. 범주형 원-핫 인코딩과 수치형 표준화 적용
6. 무작위 포레스트 회귀모델 3개 학습

가공 데이터는 `data/processed/ev_efficiency_training.csv`에 저장됩니다.

## 실행

```bash
/usr/local/bin/python3 preprocess.py
/usr/local/bin/python3 train_models.py
/usr/local/bin/python3 predict.py --make Tesla --model "Model 3" --model-year 2023 --battery 75 --start-soc 20 --target-soc 80 --charger-kw 50 --temperature 18 --season winter --style normal --payload 350 --speed 70 --current-soc 50 --tariff 320
```

모델과 평가 지표는 `models/` 폴더에 저장됩니다.
