import mediapipe as mp
import sys

print("MediaPipe imported", flush=True)
print("File:", mp.__file__, flush=True)
print("Has solutions:", hasattr(mp, "solutions"), flush=True)

sys.exit()