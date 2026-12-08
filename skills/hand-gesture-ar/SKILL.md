---
name: hand-gesture-ar
description: MediaPipe로 웹캠에서 손가락을 인식하고, 제스처(손바닥·주먹·검지·브이·엄지 척·락·OK, 양손 콤보)에 따라 마법진·파이어볼·네온 궤적·별·하트·번개·에너지 오브 같은 증강(AR) 이펙트를 실시간으로 띄우는 Python 프로그램을 만들고 실행한다. "손 인식 웹캠 코드", "mediapipe 손가락 인식", "제스처 이펙트", "손동작 AR", "핸드 트래킹 이펙트 만들어줘" 같은 요청에 사용.
---

# 손 제스처 AR 이펙트 (MediaPipe 웹캠)

웹캠 영상에서 MediaPipe HandLandmarker로 손 21개 관절을 추적하고, 관절 위치로 제스처를 판별해 OpenCV로 파티클·글로우 이펙트를 그리는 프로그램이다.
완성본이 `scripts/hand_ar_effects.py`에 있으므로 처음부터 새로 짜지 말고 이 파일을 복사한 뒤 요청에 맞게 고친다.

## 절차

1. 사용자가 위치를 말하지 않았다면 현재 작업 폴더에 만든다. 같은 이름의 파일이 이미 있으면 덮어쓰기 전에 내용을 확인한다.
2. 이 스킬 폴더의 `scripts/hand_ar_effects.py`, `scripts/requirements.txt`를 대상 폴더에 복사한다.
3. 가상환경을 만들고 패키지를 설치한다.
   ```bash
   python -m venv .venv
   .venv/Scripts/python -m pip install -r requirements.txt   # macOS/Linux: .venv/bin/python
   ```
   Windows에서 opencv DLL 설치 중 `WinError 5 액세스 거부`가 나면 한 번 더 설치하면 대개 해결된다.
4. 요청에 따라 수정한다 (아래 "수정 포인트").
5. 실행 전 확인: `python -c "import hand_ar_effects"`로 import 오류가 없는지 본다.
6. 실행은 창을 띄우는 GUI 프로그램이므로 **백그라운드로** 실행한다: `.venv/Scripts/python hand_ar_effects.py`. 처음 실행 때 모델(`models/hand_landmarker.task`, 약 8MB)을 Google 저장소에서 자동으로 받는다.
7. 사용자에게 제스처 표와 단축키를 알려준다. 실제 웹캠 앞에서 확인하지 못했다면 그렇다고 밝힌다.

## 버전 주의 (중요)

- mediapipe **0.10.30 이상에는 예전 `mp.solutions.hands` API가 없다.** 이 스크립트는 Tasks API(`mediapipe.tasks.python.vision.HandLandmarker`, `RunningMode.VIDEO`)를 쓴다. 인터넷 예제의 `mp.solutions` 코드로 바꾸지 않는다.
- `detect_for_video`의 타임스탬프(ms)는 반드시 단조 증가해야 한다. 스크립트가 `max(ts, last_ts + 1)`로 보장한다.
- 프레임은 감지 전에 좌우 반전(거울 모드)한다. MediaPipe의 Left/Right 라벨은 거울 영상을 기준으로 하므로 이 순서를 유지한다.

## 제스처 → 이펙트

| 제스처 | 판별 | 이펙트 |
|---|---|---|
| `OPEN` ✋ | 다섯 손가락 모두 펴짐 | 회전하는 마법진 |
| `FIST` ✊ | 네 손가락 접힘, 엄지 아래 | 파이어볼 (불꽃 파티클) |
| `POINT` ☝️ | 검지만 펴짐 | 무지개 네온 궤적 |
| `V` ✌️ | 검지+중지 | 별 파티클 |
| `THUMBS_UP` 👍 | 네 손가락 접힘, 엄지 끝이 검지 뿌리보다 위 | 하트 |
| `ROCK` 🤘 | 검지+새끼 | 손끝 번개 |
| `OK` 👌 | 엄지-검지 끝이 맞닿고 나머지 펴짐 | 에너지 오브 |
| 양손 `POINT` | | 두 검지 사이 번개 빔 |
| 양손 `OPEN` | | 두 손 사이 에너지 구체 |

단축키: `q`/`ESC` 종료, `s` 스크린샷(`screenshots/`), `l` 관절 표시 토글, `c` 이펙트 초기화.
실행 옵션: `--camera N`, `--width`, `--height`, `--hands`.

## 코드 구조 (`hand_ar_effects.py`)

- `fingers_up(pts)`: [엄지, 검지, 중지, 약지, 새끼] 펴짐 여부. 손가락은 끝(tip)이 PIP 관절보다 손목에서 1.12배 이상 멀면 펴짐. 엄지는 새끼 뿌리(17)·검지 뿌리(5)와의 거리로 판단. 기준 길이는 손목(0)~중지 뿌리(9) 거리(`palm`).
- `classify(pts)`: 위 결과로 제스처 문자열 반환. 새 제스처는 여기에 조건을 추가한다 (구체적인 조건을 먼저 검사).
- `EffectEngine.smooth_gesture`: 최근 5프레임 다수결로 깜빡임 방지.
- `EffectEngine.update(dt, hands, glow, solid_ops)`: 제스처별 이펙트를 `glow` 레이어(가산 합성)에 그리고 파티클을 생성. 양손 콤보도 여기서 처리.
- `ParticleSystem` / `Particle`: kind = `fire`, `spark`, `star`, `heart`. 하트만 `draw_solid`로 원본 위에 불투명하게 그리고, 나머지는 `draw_glow`.
- 그리기 도구: `draw_magic_circle`, `draw_orb`, `draw_bolt`(중점 변위 번개), `star_poly`, `heart_poly`.
- `composite_glow`: glow 레이어를 1/4 해상도로 블러해 후광을 만들고 가산 합성 (720p에서 성능을 위해 저해상도 처리).
- `process_frame`: 감지 → 제스처 → 이펙트 → 합성 → 관절 그리기. `main`: 카메라 루프와 키 처리.

## 수정 포인트

- **새 제스처/이펙트 추가**: `classify`에 조건 → `EFFECT_NAMES`에 이름 → `EffectEngine.update`에 `elif g == "새이름":` 블록.
- **이미지(PNG) 스티커 붙이기**: `cv2.imread(path, cv2.IMREAD_UNCHANGED)`로 알파 채널을 읽고, `draw_solid` 단계에서 손 위치에 알파 블렌딩한다. 크기는 `palm`에 비례시킨다.
- **인식이 잘 안 될 때**: `fingers_up`의 `1.12`(손가락), `0.45`(엄지), `classify`의 `0.35`(OK 집기 거리), `0.3`(엄지 척 높이)을 조정.
- **느릴 때**: `--width 640 --height 480`, 또는 `ParticleSystem.MAX`와 파티클 생성 수를 줄인다.
- **화면 글자**: OpenCV `putText`는 한글을 못 그린다. HUD는 영어로 두거나, 한글이 꼭 필요하면 Pillow `ImageFont`로 그린다. `put_text`는 같은 두께로 오프셋 그림자를 그린다 (두께를 바꾸면 글자 간격이 어긋남).

## 검증 방법 (웹캠 없이)

웹캠 없이도 가짜 손 관절 21점을 만들어 `classify()`가 각 제스처를 맞게 판별하는지, `EffectEngine.update()` + `composite_glow()`로 그린 프레임을 PNG로 저장해 이펙트가 보이는지 확인할 수 있다. 실제 웹캠 테스트를 못 했다면 사용자에게 그렇게 말한다.
