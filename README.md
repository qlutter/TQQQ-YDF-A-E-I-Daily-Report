# TQQQ YDF V3.1 | A · E · I 일일 자동화

원본 Colab의 **YDF Gradient Boosted Trees** 2개 분포(고정 수익률/ATR 정규화)를 모델별로 사용합니다. Pine 근사 모델, 앙상블 투표, 다른 학습 라이브러리로 바꾸지 않았습니다.

## 1. 실제 적용 규칙
| 모델 | 지표 수 | 확률 목표 | BUY 기준 |
|---|---:|---|---:|
| A | 9 | 5거래일 뒤 종가 > 신호일 종가 | 65% 이상 |
| E | 21 | 동일한 상승 목표 | 70% 이상 |
| I | 44 | 5거래일 수익률 >= 0.5 × ATR14/종가 × √5 | 40% 이상 |

첨부 ZIP의 `policy_rules.csv`에서 **WF** 행을 그대로 선택했습니다. 고정(fixed) 정책이나 별도 E +1% preset을 혼용하지 않습니다.
각 모델은 별도 $30,000 가상 계좌이며, 한 모델당 한 포지션만 허용합니다.
신호는 종가 확정 후, 진입은 다음 미국 거래일 시가, 청산은 신호일로부터 5번째 미국 거래일 종가입니다.
청산일에 새 기준을 충족하면 다음 시가 재진입 가능합니다. 보유 중 확률이 하락해도 원본과 다르게 임의 조기 청산하지 않습니다.
진입/청산 비용 각각 0.05%, 수정 OHLC 사용. 실제 주문 기능이나 증권사 연동은 없습니다.

## 2. GitHub 설치 (Windows도 가능)
1. GitHub에서 **Private** 빈 저장소를 만듭니다. 저장소 이름 예: `tqqq-ydf-aei`. README 자동 생성은 끕니다.
2. 이 ZIP을 풀고, 바로 아래에 `.github`, `daily.py`, `seed`가 보이는 폴더에서 Git Bash 또는 PowerShell 실행.
3. GitHub 계정에 인증한 뒤 아래 명령을 실행합니다. 저장소 주소는 자신의 실제 주소로 변경합니다.

```bash
git init
git add .
git commit -m "Initial TQQQ YDF AEI daily"
git branch -M main
git remote add origin https://github.com/YOUR_ACCOUNT/tqqq-ydf-aei.git
git push -u origin main
```

웹 업로드로 올려도 되지만 숨김 폴더 `.github/workflows/daily.yml`까지 반드시 포함해야 합니다.
4. 저장소 Settings → Actions → General → Workflow permissions에서 **Read and write permissions** 선택. 기본 브랜치에 봇 커밋이 가능한지 확인합니다.
5. Settings → Secrets and variables → Actions → **New repository secret** 세 개를 생성합니다.

| Secret | 값 |
|---|---|
| SMTP_USER | 메일 발신 Gmail 주소 |
| SMTP_PASSWORD | Google 계정 2단계 인증 후 생성한 앱 비밀번호 (일반 로그인 비밀번호 아님) |
| MAIL_TO | 메일을 받을 본인 주소 |

Gmail 이외 서비스는 Variables에 SMTP_HOST, SMTP_PORT 설정(465 SSL, 그 외 STARTTLS). 앱 비밀번호는 Google 계정 정책에 따라 사용 가능 여부가 다릅니다. 비밀번호를 코드에 직접 넣지 마세요.
6. Actions → **TQQQ A E I Daily** → Run workflow. 첫 실행은 Send email 체크 해제: 실제 Yahoo 데이터 갱신/원본 추론/학습을 테스트하되 state를 커밋하지 않고 이메일도 보내지 않습니다.
7. 확인 후 다시 Run workflow에서 Send email 체크: 실제 기록 및 메일 송신을 시작합니다. 이후 자동 실행.

## 3. 스케줄
```yaml
schedule:
  - cron: '0 23 * * *'
```
매일 UTC 23:00 = 다음 한국 날짜 오전 08:00. 정규장 미국 동부 16:00 마감은 한국 서머타임 05:00, 겨울 06:00입니다. 거래소 캘린더로 미국 휴일, 주말, 조기 폐장을 처리합니다. 확정 장마감 후 20분 유예를 적용합니다.
GitHub 스케줄은 정각 실행을 보장하지 않으며 지연/누락 가능성이 있습니다. 지연으로 다음 거래일 개장 후 실행됐다면 새 가상 매수를 소급 생성하지 않습니다.
휴일에도 메일은 오되 최신 거래일과 **신규 신호 없음**을 명시합니다. 같은 거래일에는 재학습/신호 중복 발행하지 않습니다. 첫 실행은 현재 최신 거래일에 아직 다음 개장 전이면 신호를 발행합니다.

## 4. 학습
- 원본 44개 지표, 분류 구간, 확률 합산, YDF 0.15.0, 모델별 저장 best_params, seed=42, 2 threads, 시간순 85%/15% validation 및 경계 purge 유지.
- 최초 원본 기준일(2026-12-24) 실행은 제공된 6개 모델을 사용합니다. 이후 새로운 거래일마다 재학습하는 것이 기본입니다. 원본 WF 20거래일 주기로 맞추려면 Repository Variables에 RETRAIN_EVERY=20 설정. 수동 실행에도 입력값 지정 가능.
- 정답이 확정된 데이터만 사용합니다. 학습/조기종료 구간 사이에 label exit-date 누수를 허용하지 않습니다.
- 매일 Optuna 100회 재탐색이나 매수 기준 재최적화는 하지 않습니다. 매수 기준은 고정입니다.
- 초기 10년 데이터 시작일을 고정해 전체 수정주가를 새로 받습니다. 시간이 흐르면서 학습 이력이 늘어나며 원본의 이동 10년 조회와 달라질 수 있습니다. 제공 원본의 시작점과 계산이력은 유지하는 선택입니다.
- Yahoo TQQQ/QQQ/VIX 중 최신 거래일이 누락되거나 OHLC 오류가 있으면 재시도 후 실패 처리; 낡은 데이터로 새 신호를 발행하지 않습니다.
- GitHub 실행 로그와 Actions 실패 알림을 확인하세요. Yahoo 인터페이스 변경, 데이터 지연/정정, GitHub 스케줄 지연은 별도 외부 의존성입니다.

## 5. 성과 추적
`runtime/`이 GitHub에 자동 커밋됩니다(비공개 저장소 권장).
- state.json: 거래 상태, 계좌, 청산 예정일, 불변 발행 확률
- signals.csv: 모델별 날짜/확률 13개/진입·청산 예정/의사결정/학습 기준일
- trades.csv: 완료 가상거래, 수익률, 비용 반영 자산
- equity.csv: 날짜별 평가액, 낙폭, 매수보유 비교, 체결/청산 이벤트
- metrics.csv: 최신 일간 및 누적수익률, MDD, 거래수/승률, 실현/미실현 손익
- forecast_scores.csv: 발행 후 5거래일 결과가 확정된 예측의 적중 여부와 Brier
- report.txt: 매일 이메일 본문
- prices_*.csv: 최신 전체 수정 OHLCV
- models/: 최신 재학습 6개 YDF 모델(이전 버전은 Git 커밋 이력)
- email_receipt.txt: 동일 보고서 날짜/거래일 메일 재발송 방지

성과는 최초 실제 운영부터 새로 측정하고 과거 백테스트 수익률과 합치지 않습니다. 누락된 실행일에는 이전에 예약된 가상 거래만 정산하며 미발행 신호를 만들어 과거 매수하지 않습니다. 수정가격 정정 때문에 과거 모의체결과 실제 거래가 다를 수 있습니다. SMTP 승인 직후 영수증 커밋 실패의 경우 예외적으로 재발송될 수 있습니다. 이메일을 받기 전에 기록이 생성될 수 있으므로, 전송 실패는 Actions 상태에서 따로 확인하십시오.

## 6. Colab
`Colab_Daily_Preview.ipynb`을 Colab에서 열고 이 ZIP을 업로드하면 동일 모듈을 사용한 오프라인 재현, 최신 데이터 미리보기를 할 수 있습니다. 원본 노트북은 `original_V3_1.ipynb`로 보존했습니다.
Colab 세션은 항상 켜둘 필요 없습니다. GitHub Actions가 동일 Python 코드를 독립 실행합니다. Colab은 검증·수정용이며 GitHub 운영 state와 별도로 유지합니다.

## 7. 로컬 검증
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python daily.py --offline --out demo_runtime
python daily.py --offline --asof 2026-12-17 --out demo_runtime_2
python daily.py --offline --asof 2026-12-24 --out demo_runtime_2
```
오프라인 테스트에는 실제 제공 ZIP의 과거 데이터 및 원본 모델을 사용합니다. 실시간 Yahoo 다운로드, Gmail SMTP 실제 발송, 사용자의 GitHub 저장소에 배포는 별도 확인이 필요합니다. 샘플은 투자 추천이 아닌 2026-12-24 기준 역사적 원본 출력입니다.
