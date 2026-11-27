
import cv2

# Open the laptop webcam
cap = cv2.VideoCapture(0)

# Check if camera opened successfully
if not cap.isOpened():
    print("Error: Camera could not be opened.")
    raise SystemExit

print("Camera started successfully!")
print("Press Q to close the camera.")

while True:
    # Capture a frame from the webcam
    success, frame = cap.read()

    if not success:
        print("Failed to capture frame.")
        break

    # Flip the image like a mirror
    frame = cv2.flip(frame, 1)

    # Display the webcam video
    cv2.imshow("Hand Gesture Recognition", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release camera and close windows
cap.release()
cv2.destroyAllWindows()
