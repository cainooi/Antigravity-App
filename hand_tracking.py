
import cv2 # type: ignore
import mediapipe as mp # type: ignore
from mediapipe.tasks import python # type: ignore
from mediapipe.tasks.python import vision # type: ignore
import pyautogui # type: ignore
import numpy as np # type: ignore
import math
from collections import deque
import time
import pygame # type: ignore
from typing import Optional, Any

pyautogui.PAUSE = 0

# --- Global State for Keyboard ---
last_kb_toggle = 0

# --- Global State for Smooth Cursor ---
smoothening = 5
plocX, plocY = 0, 0

# --- App State Management ---
class AntigravityApp:
    def __init__(self):
        # Configuration
        self.screen_w, self.screen_h = pyautogui.size()
        self.margin = 100
        pyautogui.FAILSAFE = False
        
        # Adjustable HUD settings
        self.smoothing_value = 5
        self.pinch_threshold = 40
        
        # State
        self.is_dragging = False
        self.pinch_frames = 0
        self.last_hand_time = time.time()
        self.anime_mode = False
        self.fist_timer = 0.0
        
        # Scrolling state
        self.prev_scroll_y: Optional[int] = None
        self.scroll_sensitivity = 20
        
        # Swipe state
        self.last_swipe_time = 0.0
        self.swipe_cooldown = 1.5
        self.prev_palm_x: Optional[int] = None
        self.swipe_msg_time = 0.0
        self.kb_msg_time = 0.0
        
        # Volume state
        self.prev_vol_y: Optional[int] = None
        
        # Standby state
        self.standby_mode = False
        self.fist_hold_start = 0.0
        
        # History
        self.trail_history = deque(maxlen=15)
        
        # Audio (Safe sound references)
        self.click_s, self.power_s, self.hum_s = self._init_audio()

    def _init_audio(self):
        """Safely initialize Pygame mixer and sounds."""
        try:
            pygame.mixer.pre_init(44100, -16, 2, 512)
            pygame.mixer.init()
            s_rate = 44100
            
            # Click
            samples_click = int(s_rate * 0.05)
            buf_click = np.zeros((samples_click, 2), dtype=np.int16)
            for i in range(samples_click):
                t = float(i) / s_rate
                val = int(32767 * math.sin(2 * math.pi * 1000 * t) * math.exp(-t * 50))
                buf_click[i][0] = buf_click[i][1] = val
            click = pygame.sndarray.make_sound(buf_click)

            # Power
            samples_p = int(s_rate * 0.6)
            buf_p = np.zeros((samples_p, 2), dtype=np.int16)
            for i in range(samples_p):
                t = float(i) / s_rate
                freq = 150 + 400 * (t / 0.6)
                val = int(32767 * math.sin(2 * math.pi * freq * t) * (1 - t/0.6))
                buf_p[i][0] = buf_p[i][1] = val
            power = pygame.sndarray.make_sound(buf_p)

            # Hum
            samples_h = int(s_rate * 1.0)
            buf_h = np.zeros((samples_h, 2), dtype=np.int16)
            for i in range(samples_h):
                t = float(i) / s_rate
                val = int(10000 * (math.sin(2 * math.pi * 60 * t) + 0.3 * math.sin(2 * math.pi * 120 * t)))
                buf_h[i][0] = buf_h[i][1] = val
            hum = pygame.sndarray.make_sound(buf_h)
            
            return click, power, hum
        except:
            return None, None, None

    def _safe_play(self, sound_obj: Any, loops: int = 0):
        if sound_obj is not None:
            try: sound_obj.play(loops)
            except: pass

    def _safe_stop(self, sound_obj: Any):
        if sound_obj is not None:
            try: sound_obj.stop()
            except: pass

    def _safe_vol(self, sound_obj: Any, vol: float):
        if sound_obj is not None:
            try: sound_obj.set_volume(vol)
            except: pass

    def draw_hud(self, frame, tip8):
        h, w, _ = frame.shape
        overlay = frame.copy()
        
        # Backgrounds (Translucent Glass)
        cv2.rectangle(overlay, (50, 20), (250, 50), (20, 20, 20), -1)
        cv2.rectangle(overlay, (w-250, 20), (w-50, 50), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        # Dynamic Fills
        s_fill = int(((self.smoothing_value - 1) / 19) * 200)
        cv2.rectangle(frame, (50, 20), (50 + s_fill, 50), (255, 200, 0), -1)
        
        p_fill = int(((self.pinch_threshold - 10) / 90) * 200)
        cv2.rectangle(frame, (w-250, 20), (w-250 + p_fill, 50), (0, 200, 255), -1)

        # Sharp Text
        cv2.putText(frame, f"Smooth: {self.smoothing_value}", (60, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Pinch: {self.pinch_threshold}", (w-240, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        if tip8:
            ix, iy = int(tip8.x * w), int(tip8.y * h)
            if 50 < ix < 250 and 20 < iy < 50:
                self.smoothing_value = max(1, int(((ix - 50) / 200) * 19) + 1)
            if (w-250) < ix < (w-50) and 20 < iy < 50:
                self.pinch_threshold = max(10, int(((ix - (w-250)) / 200) * 90) + 10)

    def draw_fx(self, frame, lm, active_ids, color):
        h, w, _ = frame.shape
        if active_ids and len(active_ids) >= 2:
            t_pos = (int(lm[4].x * w), int(lm[4].y * h))
            for fid in active_ids[1:]:
                f_pos = (int(lm[fid].x * w), int(lm[fid].y * h))
                cv2.line(frame, t_pos, f_pos, color, 2)
                cv2.circle(frame, f_pos, 8, color, -1)
            cv2.circle(frame, t_pos, 8, color, -1)

    def draw_anime_vfx(self, frame, hand1, hand2):
        h, w, _ = frame.shape
        p1 = (int(hand1[9].x * w), int(hand1[9].y * h))
        p2 = (int(hand2[9].x * w), int(hand2[9].y * h))
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        dist = math.hypot(p1[0]-p2[0], p1[1]-p2[1])
        radius = int(dist / 2.5)

        if radius > 10:
            self._safe_vol(self.hum_s, min(1.0, radius / 250))
            overlay = frame.copy()
            for r_ext, alpha, clr in [(0, 0.4, (255, 120, 0)), (15, 0.3, (255, 180, 0)), (30, 0.2, (255, 230, 0))]:
                cv2.circle(overlay, mid, radius + r_ext, clr, -1)
                cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            cv2.circle(frame, mid, int(radius * 0.4), (255, 255, 255), -1)

    def run(self):
        base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
        options = vision.HandLandmarkerOptions(
            base_options=base_options, running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.7, min_hand_presence_confidence=0.7, min_tracking_confidence=0.7
        )
        detector = vision.HandLandmarker.create_from_options(options)
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        start_t = time.time()

        while cap.isOpened():
            success, frame = cap.read()
            if not success: continue
            cv2.normalize(frame, frame, 0, 255, cv2.NORM_MINMAX)
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ts = int((time.time() - start_t) * 1000)
            res = detector.detect_for_video(mp_img, ts)

            if len(self.trail_history) > 1:
                hist = list(self.trail_history)
                for i in range(1, len(hist)):
                    thickness = int(1 + (i / len(hist)) * 8)
                    # Sci-Fi Glow Effect (Layered lines)
                    cv2.line(frame, hist[i-1], hist[i], (255, 255, 0), thickness + 2) # Outer Cyan
                    cv2.line(frame, hist[i-1], hist[i], (255, 255, 255), thickness // 2 + 1) # Inner White Core

            if self.standby_mode:
                # Standby Overlay
                cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 20) # Thick red border
                cv2.putText(frame, "STANDBY MODE ACTIVE", (w//2-250, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)

            if res.hand_landmarks:
                self.last_hand_time = time.time()
                lm = res.hand_landmarks[0]
                self.draw_hud(frame, lm[8])
                
                # Logic
                dist_09 = math.hypot((lm[0].x - lm[9].x)*w, (lm[0].y - lm[9].y)*h)
                at = self.pinch_threshold * (150 / max(dist_09, 50))
                ix, iy = int(lm[8].x * w), int(lm[8].y * h)

                # Case-wide standby toggle detection (Closed Fist)
                is_fist = all(lm[i].y > lm[i-2].y for i in [4, 8, 12, 16, 20])
                if is_fist:
                    if self.fist_hold_start == 0: self.fist_hold_start = time.time()
                    elif time.time() - self.fist_hold_start >= 2.0:
                        self.standby_mode = not self.standby_mode
                        self._safe_play(self.power_s)
                        self.fist_hold_start = 0
                        time.sleep(0.5)
                else: self.fist_hold_start = 0

                if self.standby_mode:
                    cv2.putText(frame, "HOLD FIST TO WAKE", (w//2-100, h//2+50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.imshow('Antigravity Pro', frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'): break
                    continue

                self.draw_hud(frame, lm[8])

                if self.anime_mode:
                    if len(res.hand_landmarks) >= 2:
                        self.draw_anime_vfx(frame, lm, res.hand_landmarks[1])
                else:
                    # Virtual Keyboard Toggle (Closed Fist: 8, 12, 16, 20 folded)
                    global last_kb_toggle
                    is_kb_fist = all(lm[i].y > lm[i-2].y for i in [8, 12, 16, 20])
                    
                    if is_kb_fist:
                        if time.time() - last_kb_toggle > 2.0:
                            pyautogui.hotkey('win', 'ctrl', 'o')
                            print('Keyboard toggled via hotkey!')
                            
                            last_kb_toggle = time.time()
                            self.kb_msg_time = time.time() + 2.0  # Show message for 2 seconds

                    if time.time() < self.kb_msg_time:
                        cv2.putText(frame, "KEYBOARD TOGGLED", (w//2-150, h//2 - 100), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

                    self.trail_history.append((ix, iy))

                    # Peace Sign Scrolling
                    is_peace = (lm[8].y < lm[6].y and lm[12].y < lm[10].y and 
                                lm[16].y > lm[14].y and lm[20].y > lm[18].y)
                    
                    if is_peace:
                        cv2.circle(frame, (ix, iy), 10, (0, 255, 255), -1)
                        mx, my = int(lm[12].x * w), int(lm[12].y * h)
                        cv2.circle(frame, (mx, my), 10, (0, 255, 255), -1)

                        prev_y = self.prev_scroll_y
                        if prev_y is not None:
                            y_diff = prev_y - iy
                            if abs(y_diff) > 3: # 3-pixel deadzone
                                pyautogui.scroll(int(y_diff * self.scroll_sensitivity))
                        
                        self.prev_scroll_y = iy
                        continue

                    self.prev_scroll_y = None

                    # Swipe Gesture (Alt + Tab)
                    is_palm = all(lm[i].y < lm[i-2].y for i in [4, 8, 12, 16, 20])
                    palm_x = int(lm[9].x * w)
                    
                    if is_palm:
                        p_x = self.prev_palm_x
                        if p_x is not None and (time.time() - self.last_swipe_time > self.swipe_cooldown):
                            dx = palm_x - p_x
                            if abs(dx) > 150:
                                pyautogui.hotkey('alt', 'tab')
                                self.last_swipe_time = time.time()
                                self.swipe_msg_time = time.time() + 1.5
                        self.prev_palm_x = palm_x
                    else:
                        self.prev_palm_x = None

                    if time.time() < self.swipe_msg_time:
                        cv2.putText(frame, "SWIPE DETECTED", (w//2-100, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 100, 0), 3)
                        cv2.arrowedLine(frame, (w//2-50, h//2+50), (w//2+50, h//2+50), (255, 100, 0), 5)
                    
                    if is_palm:
                        # Bypass mouse while palm is open (swiping)
                        continue

                    # Volume Control (Shaka Pose)
                    # Thumb(4) and Pinky(20) up, 8,12,16 down
                    is_shaka = (lm[4].y < lm[3].y and lm[20].y < lm[18].y and 
                                all(lm[i].y > lm[i-2].y for i in [8, 12, 16]))
                    
                    if is_shaka:
                        # Draw purple glowing line
                        cv2.line(frame, (int(lm[4].x*w), int(lm[4].y*h)), (int(lm[20].x*w), int(lm[20].y*h)), (255, 0, 255), 4)
                        cv2.putText(frame, "VOLUME MODE", (w-200, h-50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
                        
                        curr_y = int(lm[0].y * h) # Wrist
                        p_vol_y = self.prev_vol_y
                        if p_vol_y is not None:
                            dy = p_vol_y - curr_y
                            if abs(dy) > 5: # 5px deadzone
                                if dy > 0: pyautogui.press('volumeup')
                                else: pyautogui.press('volumedown')
                        self.prev_vol_y = curr_y
                        continue
                    
                    self.prev_vol_y = None

                    # Mouse coordinates interpolation
                    sx = np.interp(ix, (self.margin, w - self.margin), (0, self.screen_w))
                    sy = np.interp(iy, (self.margin, h - self.margin), (0, self.screen_h))

                    # Mouse smoothing with EMA
                    global plocX, plocY
                    clocX = plocX + (sx - plocX) / smoothening
                    clocY = plocY + (sy - plocY) / smoothening
                    
                    pyautogui.moveTo(int(clocX), int(clocY))
                    plocX, plocY = clocX, clocY
                    
                    self.trail_history.append((ix, iy))

                    # Click
                    r_o, p_o = lm[16].y < lm[14].y, lm[20].y < lm[18].y
                    if r_o and p_o:
                        ti = math.hypot((lm[8].x - lm[4].x)*w, (lm[8].y - lm[4].y)*h)
                        tm = math.hypot((lm[12].x - lm[4].x)*w, (lm[12].y - lm[4].y)*h)
                        if ti < at and tm < at:
                            self.draw_fx(frame, lm, [4, 8, 12], (0, 255, 0))
                            self.pinch_frames += 1
                            if self.pinch_frames >= 2 and not self.is_dragging:
                                pyautogui.mouseDown(); self.is_dragging = True
                                self._safe_play(self.click_s)
                        elif ti < at and lm[12].y < lm[10].y:
                            self.draw_fx(frame, lm, [4, 8], (255, 0, 0))
                            if not self.is_dragging:
                                pyautogui.rightClick()
                                self._safe_play(self.click_s)
                                time.sleep(0.5)
                        else:
                            if self.is_dragging: pyautogui.mouseUp(); self.is_dragging = False
                            self.pinch_frames = 0
                    else:
                        if self.is_dragging: pyautogui.mouseUp(); self.is_dragging = False
                        self.pinch_frames = 0
                        cv2.rectangle(frame, (self.margin, self.margin), (w-self.margin, h-self.margin), (255, 0, 255), 1)
            else:
                if time.time() - self.last_hand_time > 5.0:
                    frame = (frame * 0.3).astype(np.uint8)
                    cv2.putText(frame, "IDLE", (w//2-30, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            cv2.imshow('Antigravity Pro', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
        cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    app = AntigravityApp()
    app.run()
