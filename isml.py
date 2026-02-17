from scipy.spatial import distance as dist
from imutils.video import VideoStream
from imutils import face_utils
import imutils, time, dlib, cv2, pyttsx3, numpy as np

engine = pyttsx3.init()
engine.setProperty('rate', 160)
engine.setProperty('volume', 1.0)

PREDICTOR_PATH = r"C:\Users\cks20\Desktop\drow.py\shape_predictor_68_face_landmarks.dat"

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

ALERT_TRIGGERED = False
def voice_alert_instant():
    global ALERT_TRIGGERED
    if not ALERT_TRIGGERED:
        ALERT_TRIGGERED = True
        engine.say("Alert! Wake up!")
        engine.runAndWait()

print("[INFO] Loading facial landmark predictor...")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(PREDICTOR_PATH)
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

print("[INFO] Starting video stream...")
vs = VideoStream(src=0).start()
time.sleep(2.0)

print("\n[CALIBRATION] Keep eyes open for 5 seconds...")
open_ears = []
start_time = time.time()
while time.time() - start_time < 5:
    frame = vs.read()
    frame = imutils.resize(frame, width=500)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 0)
    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0
        open_ears.append(ear)
        cv2.putText(frame, "Calibrating... Keep eyes open!", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("Calibration", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cv2.destroyWindow("Calibration")

avg_open = np.mean(open_ears)
EYE_AR_THRESH = avg_open * 0.78
MIN_BLINK_FRAMES = 2
CLOSE_FRAMES_LIMIT = 6
SMOOTHING_FRAMES = 10
ADAPTIVE_LEARNING_RATE = 0.002
MAX_THRESH = avg_open * 0.85 

print(f"[INFO] Initial EAR threshold: {EYE_AR_THRESH:.3f}")

ALARM_ON = False
closed_frames = 0
ear_buffer = []
open_counter = 0  
OPEN_FRAMES_FOR_ADAPT = 15 

print("[INFO] Monitoring started...")
while True:
    frame = vs.read()
    frame = imutils.resize(frame, width=500)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 0)

    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0

        ear_buffer.append(ear)
        if len(ear_buffer) > SMOOTHING_FRAMES:
            ear_buffer.pop(0)
        smooth_ear = np.mean(ear_buffer)

        if smooth_ear > EYE_AR_THRESH:
            open_counter += 1
            if open_counter >= OPEN_FRAMES_FOR_ADAPT:
                EYE_AR_THRESH = min((1 - ADAPTIVE_LEARNING_RATE) * EYE_AR_THRESH +
                                    ADAPTIVE_LEARNING_RATE * smooth_ear,
                                    MAX_THRESH)
                open_counter = 0
        else:
            open_counter = 0

        cv2.drawContours(frame, [cv2.convexHull(leftEye)], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0, 255, 0), 1)

        if smooth_ear < EYE_AR_THRESH:
            closed_frames += 1
        else:
            closed_frames = 0
            ALARM_ON = False
            ALERT_TRIGGERED = False  

        if closed_frames >= CLOSE_FRAMES_LIMIT and not ALARM_ON:
            ALARM_ON = True
            voice_alert_instant()

        if ALARM_ON:
            cv2.putText(frame, "⚠ ALERT! WAKE UP!", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            cv2.putText(frame, "Monitoring...", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.putText(frame, f"EAR: {smooth_ear:.3f}  TH: {EYE_AR_THRESH:.3f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(frame, "Press 'Q' to Quit", (10, 470),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.imshow("Hyper Accurate Drowsiness Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
vs.stop()
print("[INFO] Exiting... Goodbye!")
