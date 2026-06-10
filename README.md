# KSPHM-KIMM 2026 Challenge — RULulalla

**팀명**: RULulalla  
**과제**: 구름 베어링 잔여수명(RUL) 예측  
**주관**: 한국기계연구원(KIMM) / 한국PHM학회(KSPHM)

---

## 개요

회전 기계에서 수집한 진동 신호를 분석해 롤링 베어링의 **잔여수명(Remaining Useful Life, RUL)** 을 예측하는 프로젝트입니다.  
운전 속도(RPM)가 주기적으로 변하는 **가변 운전 조건** 환경에서, 레짐 변화로 인한 신호 점프를 제거한 뒤 건전성 지표(HI)를 구성하고 LSTM으로 RUL을 회귀 예측합니다.

---

## 데이터셋

| 구분 | 내용 |
|---|---|
| 학습 베어링 | Train1 ~ Train4 (4개, 수명 전체 관측) |
| 검증 베어링 | Test1 ~ Test6 (6개, 50 cycles 관측 후 RUL 예측) |
| 샘플링 주파수 | 25,600 Hz |
| 사이클 간격 | 600 s (10분) |
| RPM 범위 | 700 ~ 950 RPM (저속 / 고속 교대) |
| 파일 형식 | TDMS (진동, 4채널) + CSV (운전조건) |

학습 데이터 사이클 수:

| 베어링 | 사이클 수 |
|---|---|
| Train1 | 126 cycles |
| Train2 | 114 cycles |
| Train3 | 89 cycles |
| Train4 | 137 cycles |

---

## 방법론 파이프라인

```
진동 TDMS
    │
    ▼
① 특징 추출 (76개: 4채널 × 19종)
    │
    ▼
② 특징 선택 — R-Score 최고: ch4_high_band
    │
    ▼
③ 운전 레짐 분류 (저속=0 / 고속=1, RPM 850 기준)
    │
    ▼
④ F2S2 파라미터 추정 (상태전이 MLE + 신호 변환)
    │
    ▼
⑤ 파티클 필터 → Health Indicator (HI)
    │
    ▼
⑥ LSTM RUL 회귀 (window=10 cycles)
    │
    ▼
⑦ RUL 예측값 (사이클 → 초 변환, ×600)
```

---

## 상세 설명

### 1단계 — 특징 추출

각 TDMS 파일(1 cycle)에서 채널당 19개 특징을 추출, 총 76개 후보:

| 그룹 | 특징 |
|---|---|
| 시간영역 진폭 | RMS, Peak, P2P, Std, Energy, Total Power |
| 충격 통계 | Skewness, Kurtosis, Crest Factor, Shape Factor, Impulse Factor, Kurt-RMS |
| 주파수 밴드 | Low(0–500 Hz), Mid(500–3000 Hz), High(3–8 kHz), BHigh(8–12.8 kHz) |
| 스펙트럼 형태 | Mean Freq, Freq Std, Spectral Entropy |

### 2단계 — R-Score 특징 선택

단조성(Monotonicity), 추세성(Trendability), 예측가능성(Prognosability)의 평균으로 최적 특징 선택:

$$\text{R-Score} = \frac{\text{Monotonicity} + \text{Trendability} + \text{Prognosability}}{3}$$

→ **`ch4_high_band`** (CH4, 3–8 kHz PSD 비율) 선택

### 3단계 — 운전 레짐 분류

- **학습**: `Operation.csv`의 600 s 윈도 평균 RPM > 850 → 고속(1), 이하 → 저속(0)
- **검증**: Operation 데이터 미제공 → `ch4_high_band`에 KMeans(2클러스터) 적용하여 레짐 추정

### 4~5단계 — F2S2 + 파티클 필터

> 참고 논문: N. Li et al., "Remaining useful life prediction of machinery under time-varying operating conditions based on a two-factor state-space model," *Reliability Engineering & System Safety*, vol. 186, pp. 88–100, 2019.

- **상태전이 MLE**: 레짐별 열화율 `r = (r_low=1, r_high)`, 드리프트 `η`, 분산 `σ²_B` 추정
- **신호 baseline 변환**: 고속 레짐 신호 → 저속 기준 조건으로 선형 사상 (RPM 점프 제거)
- **측정함수 피팅**: LOESS 평활로 `a_B, b_B, c, σ²` 추정
- **파티클 필터** (N=800): 매 cycle 시스템 상태 `x_k` 추정 → 고장 임계 D=1.0 기준 HI

HI 생성 전략:
- 학습 HI: **Leave-One-Out** — 나머지 3개 베어링으로 파라미터 추정 (정보 누설 방지)
- 검증 HI: 학습 4개 전체로 파라미터 추정 후 각 Test 베어링에 적용

### 6단계 — RUL 회귀 모델 비교

동일 HI 입력(window=10)으로 세 모델 LOO 비교:

| 모델 | 구조 | LOO Score (FPT) |
|---|---|---|
| **LSTM** | LSTM(hidden=32) → FC(1) | — |
| Transformer | Linear → TransformerEncoder(d=32, head=4, L=2) → FC(1) | — |
| TCN | DilatedConv(1→32→32, ks=3) → FC(1) | — |

**최종 모델: LSTM 선택**  
LOO 점수는 Transformer가 가장 높으나, 보수성 분석(Signed Bias 비교)에서 LSTM이  
Signed Bias 최소(+0.09), 과대 예측 면적 최소 → 안전 측 예측 우선으로 LSTM 채택.

---

## 실행 방법

### 환경 설정

```bash
conda create -n ksphm_env python=3.8.20
conda activate ksphm_env
pip install -r requirements.txt
```

### 데이터 구조

```
User/Submission/
├── data/
│   ├── Train1_Vibration/   # *.tdms (학습 베어링 1)
│   ├── Train2_Vibration/
│   ├── Train3_Vibration/
│   ├── Train4_Vibration/
│   ├── Train1_Operation.csv
│   ├── Train2_Operation.csv
│   ├── Train3_Operation.csv
│   ├── Train4_Operation.csv
│   └── Test/
│       ├── Test1/          # *.tdms (검증 베어링 1~6)
│       ├── Test2/
│       ├── ...
│       └── Test6/
├── RULulalla.ipynb         # 메인 노트북 (최종 제출)
├── requirements.txt
└── output/                 # 생성 파일 저장 위치
```

### 실행

```bash
cd User/Submission
jupyter notebook RULulalla.ipynb
```

셀을 순서대로 실행하면 특징 추출 → HI 생성 → RUL 예측 → `output/RULulalla_validation.xlsx` 생성까지 자동으로 완료됩니다.

---

## 예측 결과

| 베어링 | 예측 RUL (초) | 예측 RUL (시간) |
|---|---|---|
| Validation1 | 27,510.0 s | 7.64 hr |
| Validation2 | 56,052.5 s | 15.57 hr |
| Validation3 | 28,190.4 s | 7.83 hr |
| Validation4 | 35,294.4 s | 9.80 hr |
| Validation5 | 8,340.4 s | 2.32 hr |
| Validation6 | 7,463.7 s | 2.07 hr |

---

## 주요 출력 파일

| 파일 | 설명 |
|---|---|
| `output/feature_rscore.png` | Top-10 특징 R-Score 바 차트 |
| `output/f2s2_hi_construction.png` | F2S2 전/후 HI 비교 (RPM 점프 제거 효과) |
| `output/train_hi_loo.png` | 학습 베어링 LOO HI |
| `output/test_hi_allparams.png` | 검증 베어링 HI |
| `output/model_comparison_loo.png` | LSTM / Transformer / TCN LOO 점수 비교 |
| `output/conservative_bias_analysis.png` | 보수성 분석 (Signed Bias) |
| `output/rul_loo_lstm.png` | LSTM LOO RUL 예측 곡선 |
| `output/test_rul_lstm.png` | LSTM 검증 RUL 예측 곡선 |
| `output/RULulalla_validation.xlsx` | 최종 제출 파일 |
| `output/lstm_rul_ch4_high_band.pt` | 학습된 LSTM 가중치 |

---

## 의존 패키지

| 패키지 | 버전 |
|---|---|
| Python | 3.8.20 |
| torch | 2.4.1 (+cu121) |
| numpy | 1.24.3 |
| scipy | 1.10.1 |
| scikit-learn | 1.3.2 |
| pandas | 2.0.3 |
| nptdms | 1.10.0 |
| matplotlib | 3.7.2 |
| openpyxl | 3.1.5 |

---

## 파일 구성

```
.
├── User/
│   └── Submission/
│       ├── RULulalla.ipynb         # 최종 제출 노트북
│       ├── RULulalla_report.pdf    # 최종 보고서
│       ├── requirements.txt
│       ├── data/                   # 입력 데이터 (별도 제공)
│       └── output/                 # 실행 결과물
└── README.md
```
