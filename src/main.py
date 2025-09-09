import argparse
import cv2
from hand_detector import HandDetector
from gesture_logic import classify_gesture

def draw_label(img, text, org=(30, 40)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, text, org, font, 1.0, (0, 255, 0), 2, cv2.LINE_AA)

def main():
    parser = argparse.ArgumentParser(description="Real-Time Hand Gesture Recognition")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    parser.add_argument("--width", type=int, default=960, help="Capture width")
    parser.add_argument("--height", type=int, default=540, help="Capture height")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        print("ERROR: Could not open webcam. Try a different --camera index.")
        return

    detector = HandDetector(max_num_hands=1, detection_confidence=0.6, tracking_confidence=0.6)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to grab frame.")
                break

            results = detector.process(frame)

            gesture_name = "No Hand"
            if results.multi_hand_landmarks:
                # Use the first detected hand
                hand_landmarks = results.multi_hand_landmarks[0]
                detector.draw_landmarks(frame, hand_landmarks)
                h, w = frame.shape[:2]
                gesture_name, _ = classify_gesture(hand_landmarks.landmark, (w, h))

            draw_label(frame, f"Recognized Gesture: {gesture_name}", org=(30, 40))
            cv2.imshow("Hand Gesture Recognition", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):
                break
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
