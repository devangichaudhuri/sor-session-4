import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge

import cv2
import numpy as np
import threading
import time

from ultralytics import YOLO


class YoloDetectorNode(Node):

    def __init__(self):
        super().__init__('yolo_detector')

        self.model = YOLO("yolov8s.pt")
        self.get_logger().info("YOLO model loaded")

        self.subscription = self.create_subscription(
            Image, 'camera/image', self.image_callback, 1)

        self.depth_sub = self.create_subscription(
            Image, 'camera/depth_image', self.depth_callback, 1)

        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)

        self.bridge = CvBridge()

        self.latest_frame = None
        self.depth_image = None
        self.frame_lock = threading.Lock()
        self.depth_lock = threading.Lock()

        self.running = True
        self.prev_time = time.time()

        # Mission state
        self.target_object = None
        self.state = 'WAITING'  # WAITING, SEARCHING, APPROACH, DONE

        self.STOP_DISTANCE = 0.6  # metres

        self.spin_thread = threading.Thread(target=self.spin_thread_func, daemon=True)
        self.spin_thread.start()

        self.input_thread = threading.Thread(target=self.input_thread_func, daemon=True)
        self.input_thread.start()

    def spin_thread_func(self):
        while rclpy.ok() and self.running:
            rclpy.spin_once(self, timeout_sec=0.05)

    def input_thread_func(self):
        while rclpy.ok():
            target = input("Enter target object: ").strip().lower()
            if target:
                self.target_object = target
                self.state = 'SEARCHING'
                print(f"Searching for: {target}")

    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        with self.frame_lock:
            self.latest_frame = frame

    def depth_callback(self, msg):
         with self.depth_lock:
             self.depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')

    def get_distance(self, cx, cy):
        with self.depth_lock:
            if self.depth_image is None:
                return None
            h, w = self.depth_image.shape[:2]
            x1 = max(cx - 5, 0)
            x2 = min(cx + 5, w)
            y1 = max(cy - 5, 0)
            y2 = min(cy + 5, h)
            patch = self.depth_image[y1:y2, x1:x2].astype(float)
            valid = patch[np.isfinite(patch) & (patch > 0)]
            if len(valid) == 0:
                return None
            return float(np.median(valid))

    def publish_vel(self, linear=0.0, angular=0.0):
        twist = Twist()
        twist.linear.x = linear
        twist.angular.z = angular
        self.cmd_pub.publish(twist)

    def stop(self):
        self.running = False
        self.spin_thread.join()

    def display_image(self):
        cv2.namedWindow("YOLO Detection", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow("YOLO Detection", 1600, 900)

        while rclpy.ok() and self.running:
            with self.frame_lock:
                frame = None if self.latest_frame is None else self.latest_frame.copy()

            if frame is not None:
                result = self.run_yolo(frame)
                cv2.imshow("YOLO Detection", result)

            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                self.running = False
                break

        cv2.destroyAllWindows()

    def run_yolo(self, frame):
        results = self.model(frame, conf=0.35, imgsz=640, verbose=False)

        target_found = False
        dashboard_status = "WAITING FOR TARGET"
        dashboard_distance = "N/A"
        dashboard_mode = self.state

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = self.model.names[class_id]

                # only draw box for target, skip others
                if self.target_object and class_name != self.target_object:
                    continue

                color = self.class_color(class_id)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{class_name} {confidence:.2f}"
                cv2.putText(frame, label, (x1 + 5, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                cv2.circle(frame, (cx, cy), 5, color, -1)

                if self.target_object and class_name == self.target_object:
                    target_found = True
                    distance = self.get_distance(cx, cy)

                    if distance is not None:
                        dashboard_distance = f"{distance:.2f} m"
                        print(f"Distance to {self.target_object}: {distance:.2f} m")

                        if self.state != 'DONE':
                            if distance > self.STOP_DISTANCE:
                                self.state = 'APPROACH'
                                dashboard_status = "TARGET LOCKED"
                                # steer toward center + move forward
                                error_x = cx - frame.shape[1] / 2
                                self.publish_vel(linear=0.2, angular=-error_x * 0.002)
                            else:
                                self.state = 'DONE'
                                self.publish_vel(0.0, 0.0)
                                print("Mission Completed\nTarget Reached Successfully")
                                dashboard_status = "MISSION COMPLETE"
                                # reset for bonus 3
                                self.target_object = None

        if not target_found and self.state == 'SEARCHING':
            dashboard_status = "SEARCHING..."
            print("Searching...")
            self.publish_vel(angular=0.3)

        # dashboard
        current_time = time.time()
        fps = 1.0 / max(current_time - self.prev_time, 1e-6)
        self.prev_time = current_time

        dashboard_width = 350
        dashboard = np.zeros((frame.shape[0], dashboard_width, 3), dtype=np.uint8)

        cv2.putText(dashboard, "MISSION CONTROL", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(dashboard, f"FPS : {fps:.1f}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(dashboard, f"TARGET : {self.target_object or 'NONE'}", (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
        cv2.putText(dashboard, f"STATUS : {dashboard_status}", (20, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
        cv2.putText(dashboard, f"DISTANCE: {dashboard_distance}", (20, 210),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
        cv2.putText(dashboard, f"MODE : {dashboard_mode}", (20, 250),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)

        return np.hstack((frame, dashboard))

    def class_color(self, class_id):
        np.random.seed(class_id)
        return tuple(int(c) for c in np.random.randint(100, 255, 3))


def main(args=None):
    print("OpenCV Version:", cv2.__version__)
    rclpy.init(args=args)
    node = YoloDetectorNode()
    try:
        node.display_image()
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
