
from vision.speed_detector import SpeedDetector

speed_detector = SpeedDetector()

distance = 10  # metres
time_taken = 2  # seconds

speed = speed_detector.estimate_speed(
    distance,
    time_taken
)

print("Distance:", distance, "metres")
print("Time:", time_taken, "seconds")
print("Estimated Speed:", speed, "km/h")
