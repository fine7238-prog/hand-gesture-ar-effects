"""
MediaPipe 손 인식 + 제스처별 증강(AR) 이펙트 웹캠 데모

제스처 → 이펙트
  OPEN      (손바닥 펴기)          : 회전하는 마법진
  FIST      (주먹)                 : 불꽃 파이어볼
  POINT     (검지만 펴기)          : 네온 궤적 그리기
  V         (브이)                 : 반짝이는 별 파티클
  THUMBS_UP (엄지 척)              : 하트가 떠오름
  ROCK      (검지+새끼, 🤘)        : 손끝 번개
  OK        (엄지-검지 원, 나머지 펴기) : 에너지 오브
  양손 POINT                       : 두 검지 사이 번개 빔
  양손 OPEN                        : 두 손 사이 에너지 구체

키
  q / ESC : 종료      s : 스크린샷 저장
  l       : 랜드마크 표시 토글
  c       : 이펙트 초기화

실행
  python hand_ar_effects.py [--camera 0] [--width 1280 --height 720]
"""

import argparse
import math
import os
import random
import time
import urllib.request
from collections import Counter, deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")

HAND_CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]
TIPS = [4, 8, 12, 16, 20]
PIPS = [3, 6, 10, 14, 18]
TAU = 2 * math.pi
AA = cv2.LINE_AA

EFFECT_NAMES = {
    "OPEN": "Magic Circle",
    "FIST": "Fireball",
    "POINT": "Neon Trail",
    "V": "Star Sparkles",
    "THUMBS_UP": "Hearts",
    "ROCK": "Lightning",
    "OK": "Energy Orb",
    "UNKNOWN": "-",
}


# ---------------------------------------------------------------- 유틸
def ensure_model(path=MODEL_PATH):
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"[i] 손 인식 모델 다운로드 중...\n    {MODEL_URL}")
    tmp = path + ".part"
    urllib.request.urlretrieve(MODEL_URL, tmp)
    os.replace(tmp, path)
    print(f"[i] 저장 완료: {path}")
    return path


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def ipt(p):
    return int(round(p[0])), int(round(p[1]))


def scale_color(color, k):
    k = max(0.0, min(1.0, k))
    return tuple(int(c * k) for c in color)


def lerp_color(c1, c2, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def hsv_to_bgr(h, s=1.0, v=1.0):
    hsv = np.uint8([[[int(h % 180), int(s * 255), int(v * 255)]]])
    return tuple(int(x) for x in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


# ---------------------------------------------------------------- 제스처 인식
def fingers_up(pts):
    """[엄지, 검지, 중지, 약지, 새끼] 펴짐 여부와 손바닥 크기를 반환."""
    palm = dist(pts[0], pts[9]) + 1e-6
    thumb = (
        dist(pts[4], pts[17]) > dist(pts[3], pts[17]) * 1.05
        and dist(pts[4], pts[5]) > 0.45 * palm
    )
    up = [thumb]
    for tip, pip in zip(TIPS[1:], PIPS[1:]):
        up.append(dist(pts[tip], pts[0]) > dist(pts[pip], pts[0]) * 1.12)
    return up, palm


def classify(pts):
    up, palm = fingers_up(pts)
    t, i, m, r, p = up
    pinch = dist(pts[4], pts[8]) < 0.35 * palm

    if pinch and m and r and p:
        return "OK"
    if all(up):
        return "OPEN"
    if not (i or m or r or p):
        # 엄지 끝이 검지 뿌리보다 충분히 위에 있으면 엄지 척
        if t and pts[4][1] < pts[5][1] - 0.3 * palm:
            return "THUMBS_UP"
        return "FIST"
    if i and not (m or r or p):
        return "POINT"
    if i and m and not (r or p):
        return "V"
    if i and p and not (m or r):
        return "ROCK"
    return "UNKNOWN"


def palm_center(pts):
    idx = [0, 5, 9, 13, 17]
    return (sum(pts[k][0] for k in idx) / 5, sum(pts[k][1] for k in idx) / 5)


# ---------------------------------------------------------------- 도형
_HEART = np.array(
    [
        (16 * math.sin(t) ** 3,
         -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)))
        for t in np.linspace(0, TAU, 40, endpoint=False)
    ],
    dtype=np.float32,
) / 16.0


def heart_poly(cx, cy, size):
    return (_HEART * size + (cx, cy)).astype(np.int32)


def star_poly(cx, cy, r, rot, n=5, inner=0.45):
    pts = []
    for k in range(n * 2):
        rr = r if k % 2 == 0 else r * inner
        a = rot + k * math.pi / n - math.pi / 2
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return np.array(pts, dtype=np.int32)


def bolt_points(p1, p2, rough, depth=5):
    pts = [np.array(p1, float), np.array(p2, float)]
    disp = rough
    for _ in range(depth):
        new = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            d = b - a
            n = np.array([-d[1], d[0]])
            n /= np.linalg.norm(n) + 1e-6
            new += [(a + b) / 2 + n * random.uniform(-disp, disp), b]
        pts = new
        disp /= 2
    return np.array(pts, dtype=np.int32)


def draw_bolt(img, p1, p2, color, thick=3, rough=None):
    rough = rough if rough is not None else dist(p1, p2) * 0.22
    pts = bolt_points(p1, p2, rough)
    cv2.polylines(img, [pts], False, color, thick + 2, AA)
    cv2.polylines(img, [pts], False, (255, 255, 255), max(1, thick - 1), AA)
    # 작은 가지
    if random.random() < 0.6 and len(pts) > 6:
        s = pts[random.randint(2, len(pts) - 3)]
        ang = random.uniform(0, TAU)
        ln = dist(p1, p2) * random.uniform(0.15, 0.35)
        e = (s[0] + ln * math.cos(ang), s[1] + ln * math.sin(ang))
        br = bolt_points(s, e, ln * 0.25, depth=3)
        cv2.polylines(img, [br], False, color, max(1, thick - 1), AA)


def draw_magic_circle(img, c, r, t, color):
    cx, cy = c
    ic = ipt(c)
    cv2.circle(img, ic, int(r), color, 2, AA)
    cv2.circle(img, ic, int(r * 0.82), color, 1, AA)
    cv2.circle(img, ic, int(r * 0.42), color, 2, AA)
    cv2.circle(img, ic, int(r * 0.30), color, 1, AA)
    # 바깥 눈금 (시계방향)
    for k in range(48):
        a = t * 0.8 + k * TAU / 48
        r1, r2 = r * 0.86, r * (0.97 if k % 4 == 0 else 0.91)
        cv2.line(img, ipt((cx + r1 * math.cos(a), cy + r1 * math.sin(a))),
                 ipt((cx + r2 * math.cos(a), cy + r2 * math.sin(a))), color, 1, AA)
    # 육각별 (반시계방향)
    for tri in range(2):
        pts = np.array([
            (cx + r * 0.82 * math.cos(-t * 1.2 + tri * math.pi / 3 + j * TAU / 3),
             cy + r * 0.82 * math.sin(-t * 1.2 + tri * math.pi / 3 + j * TAU / 3))
            for j in range(3)
        ], dtype=np.int32)
        cv2.polylines(img, [pts], True, color, 2, AA)
    for j in range(6):
        a = -t * 1.2 + j * math.pi / 3
        p = (cx + r * 0.82 * math.cos(a), cy + r * 0.82 * math.sin(a))
        cv2.circle(img, ipt(p), max(3, int(r * 0.07)), color, 1, AA)
    # 안쪽 회전 사각형
    sq = np.array([
        (cx + r * 0.42 * math.cos(t * 2 + j * TAU / 4), cy + r * 0.42 * math.sin(t * 2 + j * TAU / 4))
        for j in range(4)
    ], dtype=np.int32)
    cv2.polylines(img, [sq], True, color, 1, AA)


def draw_orb(img, c, r, t, color):
    pulse = 1 + 0.12 * math.sin(t * 8)
    rr = max(4, int(r * pulse))
    cv2.circle(img, ipt(c), rr, color, -1, AA)
    cv2.circle(img, ipt(c), max(2, int(rr * 0.4)), (255, 255, 255), -1, AA)
    for ring in range(3):
        n = 6 + ring * 3
        orbit = rr * (1.6 + ring * 0.5)
        speed = (2.5 - ring * 0.6) * (1 if ring % 2 == 0 else -1)
        for k in range(n):
            a = t * speed + k * TAU / n
            p = (c[0] + orbit * math.cos(a), c[1] + orbit * math.sin(a) * 0.55)
            cv2.circle(img, ipt(p), 2, color, -1, AA)


# ---------------------------------------------------------------- 파티클
class Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "max_life", "size", "color",
                 "kind", "rot", "vrot", "gravity", "drag", "phase")

    def __init__(self, x, y, vx, vy, life, size, color, kind,
                 gravity=0.0, drag=1.0, vrot=0.0):
        self.x, self.y, self.vx, self.vy = x, y, vx, vy
        self.life = self.max_life = life
        self.size, self.color, self.kind = size, color, kind
        self.gravity, self.drag = gravity, drag
        self.rot, self.vrot = random.uniform(0, TAU), vrot
        self.phase = random.uniform(0, TAU)


class ParticleSystem:
    MAX = 1500

    def __init__(self):
        self.items = []

    def emit(self, p):
        if len(self.items) < self.MAX:
            self.items.append(p)

    def clear(self):
        self.items.clear()

    def update(self, dt):
        alive = []
        for p in self.items:
            p.life -= dt
            if p.life <= 0:
                continue
            p.vy += p.gravity * dt
            p.vx *= p.drag ** (dt * 60)
            p.vy *= p.drag ** (dt * 60)
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.rot += p.vrot * dt
            alive.append(p)
        self.items = alive

    def draw_glow(self, layer):
        for p in self.items:
            k = p.life / p.max_life
            if p.kind == "fire":
                if k > 0.6:
                    col = lerp_color((0, 140, 255), (120, 240, 255), (k - 0.6) / 0.4)
                else:
                    col = lerp_color((0, 20, 160), (0, 140, 255), k / 0.6)
                cv2.circle(layer, ipt((p.x, p.y)), max(1, int(p.size * (0.35 + 0.65 * k))),
                           scale_color(col, min(1, k * 1.6)), -1, AA)
            elif p.kind == "spark":
                cv2.circle(layer, ipt((p.x, p.y)), max(1, int(p.size * k)),
                           scale_color(p.color, k), -1, AA)
            elif p.kind == "star":
                poly = star_poly(p.x, p.y, max(2, p.size * (0.4 + 0.6 * k)), p.rot)
                cv2.fillPoly(layer, [poly], scale_color(p.color, k), AA)
            elif p.kind == "heart":
                x = p.x + math.sin(p.phase + p.life * 5) * 8
                cv2.fillPoly(layer, [heart_poly(x, p.y, p.size * 1.25)],
                             scale_color((80, 40, 255), k * 0.8), AA)

    def draw_solid(self, img):
        for p in self.items:
            if p.kind != "heart":
                continue
            k = p.life / p.max_life
            x = p.x + math.sin(p.phase + p.life * 5) * 8
            s = p.size * (0.5 + 0.5 * min(1, k * 2))
            cv2.fillPoly(img, [heart_poly(x, p.y, s)], p.color, AA)
            cv2.circle(img, ipt((x - s * 0.35, p.y - s * 0.35)), max(1, int(s * 0.15)),
                       (255, 255, 255), -1, AA)


# ---------------------------------------------------------------- 메인 이펙트 엔진
class EffectEngine:
    def __init__(self):
        self.ps = ParticleSystem()
        self.trails = {}          # hand key -> deque[(x, y, time)]
        self.history = {}         # hand key -> deque[gesture]
        self.t = 0.0

    def clear(self):
        self.ps.clear()
        self.trails.clear()

    def smooth_gesture(self, key, g):
        h = self.history.setdefault(key, deque(maxlen=5))
        h.append(g)
        return Counter(h).most_common(1)[0][0]

    def update(self, dt, hands, glow, solid_ops):
        """hands: [(key, pts, gesture)]  glow: 가산 합성 레이어  solid_ops: 나중에 원본 위에 그릴 콜백."""
        self.t += dt
        t = self.t
        gestures = {}

        for key, pts, g in hands:
            gestures[key] = (g, pts)
            palm = dist(pts[0], pts[9])
            pc = palm_center(pts)

            if g == "OPEN":
                draw_magic_circle(glow, pc, palm * 1.6, t, (0, 170, 255))
                for _ in range(2):
                    a = random.uniform(0, TAU)
                    r = palm * 1.6
                    self.ps.emit(Particle(pc[0] + r * math.cos(a), pc[1] + r * math.sin(a),
                                          random.uniform(-20, 20), random.uniform(-60, -20),
                                          random.uniform(0.4, 0.9), random.uniform(2, 4),
                                          (60, 200, 255), "spark"))

            elif g == "FIST":
                c = (pc[0], pc[1] - palm * 0.25)
                for _ in range(10):
                    a = random.uniform(0, TAU)
                    rr = random.uniform(0, palm * 0.45)
                    self.ps.emit(Particle(c[0] + rr * math.cos(a), c[1] + rr * math.sin(a),
                                          random.uniform(-40, 40), random.uniform(-260, -120),
                                          random.uniform(0.35, 0.8), random.uniform(palm * 0.15, palm * 0.3),
                                          None, "fire", drag=0.97))
                cv2.circle(glow, ipt(c), int(palm * 0.4), (40, 160, 255), -1, AA)

            elif g == "POINT":
                trail = self.trails.setdefault(key, deque(maxlen=60))
                trail.append((pts[8][0], pts[8][1], t))
                cv2.circle(glow, ipt(pts[8]), int(palm * 0.12), (255, 255, 255), -1, AA)

            elif g == "V":
                for tip in (8, 12):
                    for _ in range(2):
                        a = random.uniform(-math.pi, 0)
                        sp = random.uniform(60, 220)
                        col = random.choice([(255, 255, 120), (255, 200, 255), (255, 255, 255), (120, 255, 255)])
                        self.ps.emit(Particle(pts[tip][0], pts[tip][1], sp * math.cos(a), sp * math.sin(a),
                                              random.uniform(0.6, 1.2), random.uniform(palm * 0.08, palm * 0.16),
                                              col, "star", gravity=120, drag=0.98,
                                              vrot=random.uniform(-6, 6)))

            elif g == "THUMBS_UP":
                if random.random() < 0.35:
                    col = random.choice([(90, 60, 255), (140, 80, 255), (60, 30, 220), (180, 120, 255)])
                    self.ps.emit(Particle(pts[4][0] + random.uniform(-15, 15), pts[4][1],
                                          random.uniform(-25, 25), random.uniform(-160, -90),
                                          random.uniform(1.2, 2.0), random.uniform(palm * 0.12, palm * 0.22),
                                          col, "heart"))

            elif g == "ROCK":
                for tip in (8, 20):
                    for _ in range(2):
                        a = random.uniform(0, TAU)
                        ln = palm * random.uniform(1.0, 2.2)
                        end = (pts[tip][0] + ln * math.cos(a), pts[tip][1] + ln * math.sin(a))
                        col = random.choice([(255, 180, 80), (255, 120, 180), (255, 220, 150)])
                        draw_bolt(glow, pts[tip], end, col, thick=2)

            elif g == "OK":
                c = ((pts[4][0] + pts[8][0]) / 2, (pts[4][1] + pts[8][1]) / 2)
                draw_orb(glow, c, palm * 0.22, t, (255, 140, 60))

        # ----- 양손 콤보
        if len(gestures) == 2:
            (g1, p1), (g2, p2) = gestures.values()
            if g1 == g2 == "POINT":
                for _ in range(3):
                    draw_bolt(glow, p1[8], p2[8], (255, 160, 90), thick=3)
            elif g1 == g2 == "OPEN":
                c1, c2 = palm_center(p1), palm_center(p2)
                mid = ((c1[0] + c2[0]) / 2, (c1[1] + c2[1]) / 2)
                r = max(10, min(dist(c1, c2) * 0.1, 90))
                draw_orb(glow, mid, r, t, (255, 90, 160))
                for c in (c1, c2):
                    draw_bolt(glow, c, mid, (255, 120, 200), thick=2)

        # ----- 네온 궤적 (손을 바꿔도 서서히 사라짐)
        for key in list(self.trails):
            trail = self.trails[key]
            while trail and t - trail[0][2] > 0.8:
                trail.popleft()
            if len(trail) < 2:
                if not trail:
                    del self.trails[key]
                continue
            pts = list(trail)
            for k in range(1, len(pts)):
                age = (t - pts[k][2]) / 0.8
                col = hsv_to_bgr((t * 60 + k * 3) % 180)
                cv2.line(glow, ipt(pts[k - 1]), ipt(pts[k]), scale_color(col, 1 - age),
                         max(1, int(10 * (1 - age))), AA)

        self.ps.update(dt)
        self.ps.draw_glow(glow)
        solid_ops.append(self.ps.draw_solid)


# ---------------------------------------------------------------- 렌더링
def composite_glow(frame, glow):
    """glow 레이어를 1/4 해상도로 블러해 후광을 만들고 원본에 가산 합성."""
    h, w = glow.shape[:2]
    small = cv2.resize(glow, (w // 4, h // 4), interpolation=cv2.INTER_LINEAR)
    halo = cv2.GaussianBlur(small, (0, 0), 4)
    halo = cv2.add(halo, halo)  # 후광 2배 밝게 (저해상도에서 계산)
    halo = cv2.resize(halo, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.add(frame, cv2.add(halo, glow))


def draw_landmarks(img, pts):
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, ipt(pts[a]), ipt(pts[b]), (200, 200, 200), 1, AA)
    for k, p in enumerate(pts):
        cv2.circle(img, ipt(p), 4 if k in TIPS else 2, (0, 255, 160) if k in TIPS else (255, 255, 255), -1, AA)


def put_text(img, text, org, scale=0.6, color=(255, 255, 255), thick=1):
    # 같은 두께로 상하좌우 오프셋 그림자 (두께를 바꾸면 글자 간격이 달라져 어긋남)
    x, y = org
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (2, 2)):
        cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, AA)


def draw_hud(img, hands, fps, show_lm):
    put_text(img, f"FPS {fps:4.1f}", (12, 28), 0.7, (0, 255, 200), 2)
    y = 58
    for key, _, g in hands:
        put_text(img, f"{key}: {g}  ->  {EFFECT_NAMES.get(g, '-')}", (12, y), 0.65, (255, 230, 120), 2)
        y += 28
    h = img.shape[0]
    put_text(img, "OPEN/FIST/POINT/V/THUMBS_UP/ROCK/OK | 2 hands: POINT+POINT, OPEN+OPEN", (12, h - 38), 0.5)
    put_text(img, f"[q]quit [s]screenshot [c]clear [l]landmarks:{'on' if show_lm else 'off'}", (12, h - 14), 0.5)


# ---------------------------------------------------------------- 메인
def process_frame(landmarker, frame, ts_ms, engine, dt, show_lm):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)

    hands = []
    for i, lms in enumerate(result.hand_landmarks):
        pts = [(lm.x * w, lm.y * h) for lm in lms]
        key = result.handedness[i][0].category_name if result.handedness else f"Hand{i}"
        if any(k == key for k, _, _ in hands):   # 같은 라벨 두 번 나오는 경우 구분
            key = f"{key}{i}"
        g = engine.smooth_gesture(key, classify(pts))
        hands.append((key, pts, g))

    glow = np.zeros_like(frame)
    solid_ops = []
    engine.update(dt, hands, glow, solid_ops)
    out = composite_glow(frame, glow)
    for op in solid_ops:
        op(out)
    if show_lm:
        for _, pts, _ in hands:
            draw_landmarks(out, pts)
    return out, hands


def open_camera(index, width, height):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def main():
    ap = argparse.ArgumentParser(description="MediaPipe hand gesture AR effects")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--hands", type=int, default=2)
    args = ap.parse_args()

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=ensure_model()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=args.hands,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        raise SystemExit(f"[!] 카메라 {args.camera} 를 열 수 없습니다. --camera 번호를 바꿔보세요.")

    engine = EffectEngine()
    show_lm = True
    t0 = prev = time.perf_counter()
    last_ts = -1
    fps = 0.0
    win = "Hand AR Effects"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[!] 프레임을 읽지 못했습니다.")
                break
            frame = cv2.flip(frame, 1)  # 거울 모드

            now = time.perf_counter()
            dt = min(now - prev, 0.1)
            prev = now
            fps = fps * 0.9 + (1.0 / max(dt, 1e-3)) * 0.1
            ts = max(int((now - t0) * 1000), last_ts + 1)
            last_ts = ts

            out, hands = process_frame(landmarker, frame, ts, engine, dt, show_lm)
            draw_hud(out, hands, fps, show_lm)
            cv2.imshow(win, out)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("l"):
                show_lm = not show_lm
            elif key == ord("c"):
                engine.clear()
            elif key == ord("s"):
                os.makedirs(os.path.join(BASE_DIR, "screenshots"), exist_ok=True)
                path = os.path.join(BASE_DIR, "screenshots", time.strftime("shot_%Y%m%d_%H%M%S.png"))
                cv2.imwrite(path, out)
                print(f"[i] 저장: {path}")
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
