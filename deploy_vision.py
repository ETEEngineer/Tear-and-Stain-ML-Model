import cv2
from ultralytics import YOLO
from datetime import datetime
import os

def main():
    # =====================================================================
    # 1. INITIALIZATION & HARDWARE BINDING
    # =====================================================================
    model_path = "best_patched.pt"
    try:
        model = YOLO(model_path)
        print(f"[INFO] Successfully loaded custom model from {model_path}")
    except Exception as e:
        print(f"[ERROR] Could not load model: {e}")
        return

    save_dir = "captured_images"
    os.makedirs(save_dir, exist_ok=True)
    print(f"[INFO] Storage directory initialized: {save_dir}/")

    # Windows DirectShow backend bypass for low-latency frame extraction
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  
    if not cap.isOpened():
        print("[ERROR] Could not open video source.")
        return

    print("[INFO] Target acquired. Control binds active:")
    print("       SPACE = Manual Capture")
    print("       A     = Toggle Auto-Capture")
    print("       Q     = Terminate Run")

    # Operational parameters
    auto_capture = False
    auto_interval_frames = 30
    frame_count = 0
    saved_count = 0
    CONFIDENCE_THRESHOLD = 60  # Set between 0 and 100 to filter text noise

    # =====================================================================
    # 2. CORE EXECUTION LOOP
    # =====================================================================
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to extract frame from hardware.")
            break

        frame_count += 1
        annotated_frame = frame.copy()
        
        # Stream=True utilizes generator-based memory streaming to preserve VRAM
        results = model(frame, stream=True)
        active_defects = []

        for result in results:
            annotated_frame = result.plot()  # Base YOLO rendering overlay
            
            # Extract detected classes filtering by the absolute confidence gate
            for box in result.boxes:
                confidence = int(box.conf[0] * 100)
                if confidence >= CONFIDENCE_THRESHOLD:
                    cls_id = int(box.cls[0])
                    defect_name = model.names[cls_id]
                    if defect_name not in active_defects:
                        active_defects.append(defect_name)

        detection_found = len(active_defects) > 0

        # =====================================================================
        # 3. AUTOMATED EXTRACTION SEQUENCE
        # =====================================================================
        if auto_capture and detection_found and (frame_count % auto_interval_frames == 0):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            defect_tag = "_".join(active_defects)
            filename = os.path.join(save_dir, f"auto_{defect_tag}_{timestamp}.jpg")
            
            cv2.imwrite(filename, annotated_frame)
            saved_count += 1
            print(f"[SAVED] Auto-capture: {filename} (Total: {saved_count})")

        # =====================================================================
        # 4. HUD METRIC RENDERING
        # =====================================================================
        if detection_found:
            status_color = (0, 0, 255)  # Red Alert for active anomalies
            status_text = f"ALERT: {', '.join(active_defects).upper()}"
        else:
            status_color = (0, 255, 0)  # Green Normal state
            status_text = "SYSTEM NOMINAL - CLEAR"

        # Overlay text arrays onto display buffer
        cv2.putText(annotated_frame, status_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

        auto_text = f"Auto-capture: {'ON' if auto_capture else 'OFF'}"
        cv2.putText(annotated_frame, auto_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        cv2.putText(annotated_frame, f"Saved Count: {saved_count}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Inspection Engine Deployment", annotated_frame)

        # =====================================================================
        # 5. INPUT INTERRUPT HANDLERS
        # =====================================================================
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):  # Manual override image capture
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            tag = "_".join(active_defects) if detection_found else "Manual"
            filename = os.path.join(save_dir, f"{tag}_{timestamp}.jpg")
            
            cv2.imwrite(filename, annotated_frame)
            saved_count += 1
            print(f"[SAVED] Manual capture: {filename} (Total: {saved_count})")

        elif key == ord('a'):  # Toggle capture loop state
            auto_capture = not auto_capture
            print(f"[INFO] Auto-capture state flipped to: {'ENABLED' if auto_capture else 'DISABLED'}")

        elif key == ord('q'):  # Orderly exit sequence
            break

    # Clean tear down of system processes
    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Run complete. Total saved assets: {saved_count}")

if __name__ == "__main__":
    main()