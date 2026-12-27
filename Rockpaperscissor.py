import cv2
import mediapipe as mp

# ---------------------------------
# 1. Initialize MediaPipe
# ---------------------------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ---------------------------------
# 2. Open the webcam
# ---------------------------------

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Camera not detected!")
    exit()

# ---------------------------------
# 3. Function to detect fingers
# ---------------------------------

def detect_gesture(hand_landmarks):

    # Finger tip and PIP joint IDs
    finger_pairs = [
        (8, 6),    # Index
        (12, 10), # Middle
        (16, 14), # Ring
        (20, 18)  # Little
    ]

    fingers = []

    for tip, pip in finger_pairs:

        tip_y = hand_landmarks.landmark[tip].y
        pip_y = hand_landmarks.landmark[pip].y

        if tip_y < pip_y:
            fingers.append(1)  # Open
        else:
            fingers.append(0)  # Closed

    # ---------------------------------
    # 4. Classify the gesture
    # ---------------------------------

    if fingers == [0, 0, 0, 0]:
        return "ROCK"

    elif fingers == [1, 1, 1, 1]:
        return "PAPER"

    elif fingers == [1, 1, 0, 0]:
        return "SCISSORS"

    else:
        return "UNKNOWN"


# ---------------------------------
# 5. Process camera frames
# ---------------------------------

while True:

    success, frame = camera.read()

    if not success:
        print("Unable to read camera frame")
        break

    # Mirror the camera image
    frame = cv2.flip(frame, 1)

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    # Detect the hand
    results = hands.process(rgb_frame)

    gesture = "Show Your Hand"

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw hand landmarks
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Identify gesture
            gesture = detect_gesture(hand_landmarks)

    # ---------------------------------
    # 6. Display the result
    # ---------------------------------

    cv2.putText(
        frame,
        "Gesture: " + gesture,
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Hand Gesture Recognition", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ---------------------------------
# 7. Release resources
# ---------------------------------

camera.release()
hands.close()
cv2.destroyAllWindows()

print("Program stopped successfully!")
