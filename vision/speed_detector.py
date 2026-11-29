
import cv2


class SpeedDetector:

    def __init__(self, lane_width=3.5):

        self.lane_width = lane_width
        print("Speed Detector initialized!")

    def calculate_pixel_distance(self, point1, point2):

        x1, y1 = point1
        x2, y2 = point2

        return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5

    def estimate_speed(self, distance_meters, time_seconds):

        if time_seconds <= 0:
            return 0

        speed = (distance_meters / time_seconds) * 3.6

        return round(speed, 2)
