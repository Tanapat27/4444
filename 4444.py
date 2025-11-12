import cv2
from ultralytics import YOLO

# โหลดโมเดล YOLOv8 ที่ผ่านการฝึกจาก COCO dataset
model = YOLO("yolov8n.pt")  # ใช้รุ่นเล็กเพื่อให้รันเร็ว

# เปิดกล้องเว็บแคม
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ ไม่สามารถเปิดกล้องได้")
    exit()

print("✅ เริ่มตรวจจับ 'เฉพาะรถยนต์' (กด Q เพื่อออก)...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ตรวจจับวัตถุในภาพ
    results = model(frame)

    # สร้างภาพที่มีกรอบ
    annotated_frame = frame.copy()

    for box in results[0].boxes:
        cls_id = int(box.cls[0])       # รหัสประเภทวัตถุ
        label = model.names[cls_id]    # ชื่อประเภท เช่น 'car', 'person', 'truck'
        conf = float(box.conf[0])      # ความมั่นใจของโมเดล (0-1)

        # ตรวจจับเฉพาะวัตถุที่เป็นรถ
        if label in ["car", "truck", "bus", "motorbike"]:
            # วาดกรอบรอบรถ
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # แสดงภาพ
    cv2.imshow("🚘 Car Detection (Only Vehicles)", annotated_frame)

    # กด Q เพื่อออก
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ปิดกล้องและหน้าต่าง
cap.release()
cv2.destroyAllWindows()
