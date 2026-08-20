# Face ID Smart Hygiene Bottle

제24회 임베디드SW경진대회 자유공모 출품작인 **안면인식 기반 어린이 위생 스마트 물통**의 소스코드입니다.

등록된 사용자만 얼굴 인증을 통과할 수 있으며, 인증이 연속으로 확인되면 ESP32-CAM이 서보모터를 구동해 물통 잠금을 일정 시간 해제합니다. 1차 시제품의 PC 카메라 기반 얼굴 인식 코드를 바탕으로, 2차에서는 ESP32-CAM 촬영·HTTP 제어·잠금 구동 구조로 분리했습니다.

## 핵심 구성

```text
ESP32-CAM /capture
        ↓ JPEG 프레임
Python 얼굴 검출 + LBPH 사용자 판정
        ↓ 연속 판정 + 임계값 정책
ESP32-CAM /unlock
        ↓
서보모터 잠금 해제 → 일정 시간 후 자동 잠금
```

- `src/`: 얼굴 등록, LBPH 학습, 실시간 인증 및 잠금 제어
- `firmware/`: ESP32-CAM 촬영 서버와 서보 잠금 제어 코드
- `rl/`: 테스트 로그 기반 인증 임계값 Q-learning
- `data/trials.example.csv`: 강화학습 입력 형식 예시
- `tests/`: 강화학습 정책 단위 테스트
- `Facial_Recognition_Part1.py` ~ `Part3.py`: 기존 1차 얼굴 인식 실험 코드

> 강화학습은 얼굴 특징 모델 자체를 학습하는 용도가 아닙니다. 등록자/미등록자 테스트에서 얻은 점수와 조명 데이터를 이용해 **잠금 해제 임계값**을 안전하게 조정합니다. 미등록자를 등록자로 잘못 허용하는 경우에 가장 큰 음의 보상을 부여합니다.

## 하드웨어

- AI-Thinker ESP32-CAM
- SG90 또는 동급 5 V 서보모터
- 별도 안정화 5 V 전원 권장
- 서보 신호선: GPIO 13 (microSD 미사용 기준)
- ESP32-CAM과 서보의 GND 공통 연결

서보 전류를 ESP32-CAM의 3.3 V 핀에서 직접 공급하지 마세요.

## 1. ESP32-CAM 펌웨어

1. `firmware/faceid_bottle_controller/include/secrets.example.h`를 같은 폴더의 `secrets.h`로 복사합니다.
2. Wi-Fi 정보와 충분히 긴 인증 토큰을 입력합니다.
3. PlatformIO에서 업로드합니다.

```bash
cd firmware/faceid_bottle_controller
pio run -t upload
pio device monitor
```

시리얼 모니터에 표시되는 `http://<ESP32-IP>` 주소를 기록합니다.

## 2. Python 환경

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 3. 등록 얼굴 수집

```bash
python -m src.enroll \
  --device-url http://192.168.0.50 \
  --person authorized \
  --samples 100
```

정면·측면, 가까움·멀어짐, 조명 변화를 포함해 여러 조건에서 촬영합니다.

## 4. LBPH 모델 학습

```bash
python -m src.train_model
```

`models/lbph.yml`과 `models/labels.json`이 생성됩니다. 얼굴 원본과 학습 모델은 개인정보이므로 `.gitignore`에 포함되어 있습니다.

## 5. 실제 작동

```bash
python -m src.run_controller \
  --device-url http://192.168.0.50 \
  --token CHANGE_THIS_TO_A_LONG_RANDOM_TOKEN \
  --authorized-person authorized
```

기본 안전 조건은 다음과 같습니다.

- 얼굴이 없거나 등록자가 아니면 잠금 유지
- 인증 점수가 임계값 이상인 프레임이 기본 3회 연속일 때만 해제
- 한 번 해제한 뒤에는 쿨다운 적용
- ESP32-CAM은 설정 시간이 지나면 자동으로 다시 잠금

## 6. 테스트 로그와 강화학습

등록자 테스트는 `--actual-label 1`, 미등록자 테스트는 `--actual-label 0`으로 각각 실행해 실제 로그를 수집합니다.

```bash
python -m src.collect_trials \
  --device-url http://192.168.0.50 \
  --actual-label 1 \
  --samples 60

python -m src.collect_trials \
  --device-url http://192.168.0.50 \
  --actual-label 0 \
  --samples 60
```

로그는 다음 형식으로 누적됩니다.

```csv
score,label,brightness
84.2,1,132.0
72.5,0,61.0
```

- `score`: 얼굴 유사도 점수(0~100, 높을수록 등록자와 유사)
- `label`: 실제 등록자면 `1`, 미등록자면 `0`
- `brightness`: 검출 얼굴의 평균 밝기(0~255)

```bash
python -m rl.train_q_policy \
  --input data/trials.csv \
  --output models/threshold_policy.json \
  --episodes 300
```

학습 결과는 어두움·일반·밝음 조건별 임계값으로 저장되며, `src.run_controller`가 자동으로 읽습니다. 실제 시험 기록이 없으면 보수적인 기본 임계값을 사용합니다.

## 테스트

```bash
python -m unittest discover -s tests -v
```

## 안전 및 개인정보

- 얼굴 원본, 학습 모델, Wi-Fi 비밀번호, 인증 토큰은 GitHub에 올리지 않습니다.
- 본 코드는 시제품 검증용이며 식품 접촉부의 방수·세척·재료 안전성 검증을 별도로 수행해야 합니다.
- 얼굴 오인식 가능성이 있으므로 미등록·불확실 판정은 항상 잠금 유지로 처리합니다.

## 팀

Team Qubit · 민족사관고등학교
