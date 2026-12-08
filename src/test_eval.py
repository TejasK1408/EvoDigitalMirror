import os, glob, random, time
import cv2

from utils.config import SCREEN_WIDTH, SCREEN_HEIGHT
from evolution.offspring_evaluation import OffspringEvaluator

root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
exts = (".jpg", ".jpeg", ".png", ".jfif", ".bmp", ".webp")

# 10 most recent generated offspring
gen = glob.glob(os.path.join(root, "generated_offspring", "**", "*.png"), recursive=True)
gen.sort(key=os.path.getmtime)
offspring = gen[-10:]

# 10 random gallery images stand in as parents (real parents were not saved)
pool = [p for p in glob.glob(os.path.join(root, "shopping_assets", "**", "*"), recursive=True)
        if p.lower().endswith(exts)]
parents = random.sample(pool, 10)

print("offspring:", len(offspring), "| parents:", len(parents))
assert len(offspring) == 10 and len(parents) == 10

ev = OffspringEvaluator(parents, offspring,
                        screen_width=SCREEN_WIDTH, screen_height=SCREEN_HEIGHT)
ev.start()

pos = {"x": None, "y": None}
def on_mouse(event, x, y, flags, param):
    pos["x"], pos["y"] = x, y

win = "eval test"
cv2.namedWindow(win, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
cv2.setMouseCallback(win, on_mouse)

t0 = time.perf_counter()
while time.perf_counter() - t0 < 25:          # 25 s test
    ev.update_gaze(pos["x"], pos["y"])
    cv2.imshow(win, ev.render_panel())
    if cv2.waitKey(15) & 0xFF in (ord("q"), ord("Q")):
        break
cv2.destroyAllWindows()

print("total dwell:", round(sum(ev.dwell_times.values()), 2), "s")
try:
    ev.select_survivors()
except RuntimeError as e:
    print("No gaze time recorded:", e)