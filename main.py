import cv2
from ultralytics import YOLO


video_path = "parking2.mp4"
model = YOLO("yolov8n.pt")

zones = []      # сакталган парковкалар
points = []     # учурдагы чийилип жаткан зона
draw_mode = True
detect_mode = False


frame_width = 960
frame_height = 540


def point_in_polygon(x, y, poly):
    inside = False
    n = len(poly)
    p1x, p1y = poly[0]
    for i in range(n + 1):
        p2x, p2y = poly[i % n]
        if (min(p1y, p2y) < y < max(p1y, p2y)) and x <= max(p1x, p2x):
            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y + 1e-6) + p1x
            if x < xinters:
                inside = not inside
        p1x, p1y = p2x, p2y
    return inside


def mouse(event, x, y, flags, param):
    global points
    if draw_mode and event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))


cap = cv2.VideoCapture(video_path)
ret, first_frame = cap.read()
if not ret:
    print("Video error")
    exit()

# Орто кадрга өзгөртүү
first_frame = cv2.resize(first_frame, (frame_width, frame_height))

cv2.namedWindow("Parking", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Parking", frame_width, frame_height)
cv2.setMouseCallback("Parking", mouse)


while draw_mode:
    frame = first_frame.copy()

    # Сакталган зоналарды чийүү
    for zone in zones:
        for i in range(len(zone)):
            cv2.line(frame, zone[i], zone[(i+1) % len(zone)], (0,255,255), 1)

    # Азыркы чиймени чийүү
    for i in range(len(points)-1):
        cv2.line(frame, points[i], points[i+1], (255,255,0), 1)

    cv2.putText(frame, "DRAW: left-click = point, N = save zone, S = start detection",
                (20,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 2)

    cv2.imshow("Parking", frame)
    key = cv2.waitKey(20) & 0xFF

    if key == ord('n'):
        if len(points) >= 3:
            zones.append(points.copy())
            print("Saved zone:", points)
        points = []

    if key == ord('s'):
        draw_mode = False
        detect_mode = True

    if key == ord('q'):
        exit()

recording = False
out = None

while detect_mode:
    ret, frame = cap.read()
    if not ret:
        break

    # Орто кадрга өзгөртүү
    frame = cv2.resize(frame, (frame_width, frame_height))

    results = model.predict(frame, verbose=False)[0]

    # Машиналардын борборлорун алуу
    centers = []
    for r in results.boxes:
        cls = int(r.cls[0])
        if model.names[cls] == "car":
            x1, y1, x2, y2 = map(int, r.xyxy[0])
            cx, cy = (x1+x2)//2, (y1+y2)//2
            centers.append((cx, cy))
            cv2.circle(frame, (cx, cy), 4, (0,255,0), -1)

    # Парковкаларды текшерүү
    occupied = 0
    for zone in zones:
        busy = False
        for cx, cy in centers:
            if point_in_polygon(cx, cy, zone):
                busy = True
                break

        color = (0,255,0) if not busy else (0,0,255)
        if busy: occupied += 1

        # зонаны чийүү
        for i in range(len(zone)):
            cv2.line(frame, zone[i], zone[(i+1) % len(zone)], color, 3)

    total = len(zones)
    free = total - occupied

    cv2.putText(frame, f"Total: {total} | Free: {free} | Busy: {occupied}",
                (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    if recording:
        out.write(frame)

    cv2.imshow("Parking", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if key == ord('v'):
        recording = not recording
        if recording:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter('parking470.mp4', fourcc, 20.0,
                                  (frame.shape[1], frame.shape[0]))
            print("Recording started...")
        else:
            out.release()
            out = None
            print("Recording stopped...")

cap.release()
if out:
    out.release()
cv2.destroyAllWindows()
