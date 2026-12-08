# 손 제스처 AR 이펙트 (MediaPipe 웹캠)

웹캠으로 손을 인식해 제스처에 따라 증강 이펙트를 실시간으로 띄우는 Python 프로그램입니다.
MediaPipe HandLandmarker로 손가락 21개 관절을 추적하고, OpenCV로 파티클·글로우 이펙트를 그립니다.

![demo](showcase/thumbnail.png)

데모 영상: [showcase/demo.mp4](showcase/demo.mp4) (얼굴 노출 없이 시뮬레이션한 손 관절로 렌더링)

## 제스처 → 이펙트

| 제스처 | 이펙트 |
|---|---|
| ✋ 손바닥 펴기 | 회전하는 마법진 |
| ✊ 주먹 | 파이어볼 |
| ☝️ 검지만 펴기 | 네온 궤적 |
| ✌️ 브이 | 별 파티클 |
| 👍 엄지 척 | 하트 |
| 🤘 검지+새끼 | 손끝 번개 |
| 👌 OK 사인 | 에너지 오브 |
| 양손 ☝️☝️ | 두 검지 사이 번개 빔 |
| 양손 ✋✋ | 두 손 사이 에너지 구체 |

## 실행

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python hand_ar_effects.py       # 옵션: --camera 1 --width 640 --height 480 --hands 2
```

손 인식 모델(`hand_landmarker.task`)은 처음 실행할 때 `models/` 폴더에 자동으로 다운로드됩니다.

## 키

| 키 | 동작 |
|---|---|
| `q` / `ESC` | 종료 |
| `s` | 스크린샷 저장 (`screenshots/`) |
| `l` | 손 관절 표시 켜기/끄기 |
| `c` | 이펙트 초기화 |

## 에이전트 스킬로 설치

이 프로그램을 만들고 실행하는 방법을 담은 에이전트 스킬(`skills/hand-gesture-ar`)도 들어 있습니다.

```bash
npx skills add fine7238-prog/hand-gesture-ar-effects
```

설치 후 에이전트에게 "손 제스처 웹캠 이펙트 만들어줘"처럼 요청하면 됩니다.

## 요구 사항

- Python 3.9+
- mediapipe 0.10.30+ (Tasks API 사용, `mp.solutions` 불필요)
- opencv-python, numpy

Made with Claude Code.
