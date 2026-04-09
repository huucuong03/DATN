import cv2
import numpy as np
import random
import time

W, H = 950, 560
DOT_R = 5

DOOR_X = 140                  # 1 cửa chung (line)
INSIDE_MIN_X = DOOR_X + 10
OUTSIDE_MAX_X = DOOR_X - 10

# Lane/corridor (đường đi): 2 hành lang ngang (để nhìn như lối đi)
LANES = [
    {"name": "Lane Top", "rect": (INSIDE_MIN_X, 120, W-30, 220), "color": (80, 80, 80)},
    {"name": "Lane Bot", "rect": (INSIDE_MIN_X, 340, W-30, 440), "color": (80, 80, 80)},
]

# Zones (khu vực) nằm cạnh lane
ZONES = [
    {"name": "Zone A", "rect": (260, 240, 380, 330), "color": (255, 120, 255)},
    {"name": "Zone B", "rect": (430, 240, 560, 330), "color": (120, 180, 255)},
    {"name": "Zone C", "rect": (610, 240, 740, 330), "color": (80, 255, 120)},
    {"name": "Checkout", "rect": (770, 240, 910, 330), "color": (0, 255, 255)},
]

# Spawn / behavior
SPAWN_PROB_PER_FRAME = 0.05    # xác suất sinh người mới mỗi frame (tăng/giảm)
MAX_PEOPLE = 35
SPEED_MIN, SPEED_MAX = 0.9, 1.8

# Tỉ lệ rẽ vào zone và tỉ lệ đi ra
GO_TO_ZONE_PROB = 0.012        # đang đi lane thì có thể rẽ vào zone
EXIT_PROB = 0.004              # sau một thời gian có thể quyết định ra cửa

def in_rect(x, y, rect):
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2

def pick_point_in(rect):
    x1, y1, x2, y2 = rect
    return (random.randint(x1+10, x2-10), random.randint(y1+10, y2-10))

def crossed(prev_x, x, line_x):
    return (prev_x < line_x <= x) or (prev_x > line_x >= x)

def move_towards(x, y, tx, ty, speed):
    dx, dy = tx - x, ty - y
    dist = (dx*dx + dy*dy) ** 0.5
    if dist < 2.0:
        return x, y, True
    x += (dx / (dist + 1e-9)) * speed
    y += (dy / (dist + 1e-9)) * speed
    return x, y, False

def draw_rect_fill(frame, rect, color, alpha=0.18, border=2):
    x1,y1,x2,y2 = rect
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1,y1), (x2,y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)
    cv2.rectangle(frame, (x1,y1), (x2,y2), color, border)

def main():
    people = []
    next_id = 1
    total_in = 0
    total_out = 0
    paused = False

    cv2.namedWindow("Store Flow Demo", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Store Flow Demo", W, H)

    while True:
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        frame[:] = (30, 30, 30)

        # Outside area shading
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (DOOR_X, H), (55, 55, 55), -1)
        cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

        # Door line
        cv2.line(frame, (DOOR_X, 60), (DOOR_X, H-60), (0, 255, 255), 3)
        cv2.putText(frame, "DOOR (IN/OUT)", (DOOR_X-80, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

        # Draw lanes
        for lane in LANES:
            draw_rect_fill(frame, lane["rect"], lane["color"], alpha=0.35, border=1)
            x1,y1,_,_ = lane["rect"]
            cv2.putText(frame, lane["name"], (x1+6, y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 2)

        # Draw zones
        for z in ZONES:
            draw_rect_fill(frame, z["rect"], z["color"], alpha=0.14, border=2)
            x1,y1,_,_ = z["rect"]
            cv2.putText(frame, z["name"], (x1+6, y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240,240,240), 2)

        # spawn new from outside
        if (not paused) and len(people) < MAX_PEOPLE and random.random() < SPAWN_PROB_PER_FRAME:
            y = random.randint(120, H-120)
            x = random.randint(20, OUTSIDE_MAX_X-20)
            lane = random.choice(LANES)
            tx, ty = pick_point_in(lane["rect"])  # mục tiêu đầu là vào lane
            speed = random.uniform(SPEED_MIN, SPEED_MAX)

            people.append({
                "id": next_id,
                "x": float(x), "y": float(y),
                "prev_x": float(x), "prev_y": float(y),
                "tx": float(tx), "ty": float(ty),
                "speed": speed,
                "state": "entering",         # entering -> roaming -> in_zone -> exiting
                "current_zone": None,
                "counted_in": False,
                "counted_out": False,
            })
            next_id += 1

        # occupancy stats
        occ = {z["name"]: 0 for z in ZONES}
        inside_count = 0

        # update each person
        alive = []
        for p in people:
            p["prev_x"], p["prev_y"] = p["x"], p["y"]

            if not paused:
                p["x"], p["y"], reached = move_towards(p["x"], p["y"], p["tx"], p["ty"], p["speed"])

                # clamp to screen
                p["x"] = max(8, min(W-8, p["x"]))
                p["y"] = max(8, min(H-8, p["y"]))

                # state machine
                if reached:
                    if p["state"] == "entering":
                        p["state"] = "roaming"  # đã vào lane -> bắt đầu đi lung tung trong lane/zone

                    elif p["state"] == "roaming":
                        # có thể rẽ vào zone
                        if random.random() < GO_TO_ZONE_PROB:
                            z = random.choice(ZONES)
                            p["tx"], p["ty"] = pick_point_in(z["rect"])
                            p["state"] = "in_zone"
                            p["current_zone"] = z["name"]
                        else:
                            # tiếp tục đi trong lane
                            lane = random.choice(LANES)
                            p["tx"], p["ty"] = pick_point_in(lane["rect"])

                        # có thể quyết định exit
                        if random.random() < EXIT_PROB and p["x"] > DOOR_X:
                            # mục tiêu ra ngoài cửa
                            p["tx"] = random.randint(20, OUTSIDE_MAX_X-20)
                            p["ty"] = random.randint(120, H-120)
                            p["state"] = "exiting"
                            p["current_zone"] = None

                    elif p["state"] == "in_zone":
                        # ở zone xong quay lại lane
                        lane = random.choice(LANES)
                        p["tx"], p["ty"] = pick_point_in(lane["rect"])
                        p["state"] = "roaming"
                        p["current_zone"] = None

                    elif p["state"] == "exiting":
                        # đã ra ngoài -> biến mất
                        if p["x"] < DOOR_X - 5:
                            continue  # không add vào alive => remove

            # count line crossing
            if crossed(p["prev_x"], p["x"], DOOR_X):
                if (not p["counted_in"]) and p["prev_x"] < DOOR_X and p["x"] >= DOOR_X:
                    total_in += 1
                    p["counted_in"] = True
                elif (not p["counted_out"]) and p["prev_x"] > DOOR_X and p["x"] <= DOOR_X:
                    total_out += 1
                    p["counted_out"] = True

            # inside?
            inside = p["x"] > DOOR_X
            if inside:
                inside_count += 1

            # zone membership (đếm occupancy theo vị trí hiện tại)
            for z in ZONES:
                if in_rect(p["x"], p["y"], z["rect"]):
                    occ[z["name"]] += 1
                    break

            # draw person
            color = (0, 255, 153) if inside else (255, 255, 255)
            cv2.circle(frame, (int(p["x"]), int(p["y"])), DOT_R, color, -1)
            cv2.putText(frame, str(p["id"]), (int(p["x"])+7, int(p["y"])-7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220,220,220), 1)

            # draw tiny target (optional)
            # cv2.circle(frame, (int(p["tx"]), int(p["ty"])), 2, (100,100,100), -1)

            alive.append(p)

        people = alive

        # HUD
        cv2.putText(frame, f"IN: {total_in}   OUT: {total_out}   Inside now: {inside_count}",
                    (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)
        cv2.putText(frame, time.strftime("%Y-%m-%d %H:%M:%S"),
                    (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(frame, "Keys: P=pause | R=reset counters | ESC=quit",
                    (20, H-18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

        # occupancy list
        y0 = 110
        for name, cnt in occ.items():
            cv2.putText(frame, f"{name}: {cnt}", (20, y0),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240,240,240), 2)
            y0 += 32

        cv2.imshow("Store Flow Demo", frame)
        key = cv2.waitKey(16) & 0xFF
        if key == 27:
            break
        if key in (ord('p'), ord('P')):
            paused = not paused
        if key in (ord('r'), ord('R')):
            total_in = 0
            total_out = 0

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()