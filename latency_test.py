### скрипт для тестирования задержки при распозновании изображения ###
import cv2
import torch
from ultralytics import YOLO

BUDGET_MS = 30  # the model's share of a 20 FPS frame budget
CANDIDATES = (("engine", 0), ("openvino", "cpu"))

if __name__ == "__main__":  # exports and inference can start worker processes on macOS and Windows
    frame = cv2.imread("bus.jpg")
    for fmt, device in CANDIDATES:
        if fmt == "engine" and not torch.cuda.is_available():  #checks if pytorch+gpu version is installed
            print("Skipping TensorRT: CUDA is unavailable.")
            continue
        model = YOLO(YOLO("yolo26n.pt").export(format=fmt, device=device))
        for _ in range(5):  # warm up: the first calls include one-time setup
            model(frame, device=device, verbose=False)
        runs = sorted(model(frame, device=device, verbose=False)[0].speed["inference"] for i in range(100))
        p50, p95 = runs[49], runs[94]
        verdict = "meets" if p95 <= BUDGET_MS else "misses"
        print(f"{fmt:9s} p50 {p50:5.1f} ms  p95 {p95:5.1f} ms  {verdict} the {BUDGET_MS} ms budget")