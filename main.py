from gc import is_tracked
import cv2
import numpy as np
from ultralytics import YOLO
model26n = YOLO("yolo26n.pt")   # название нейронной модели
camera1 = cv2.VideoCapture(0)   # камера с индексом 0

def track_26n (picture):   # прогоняет кадр через нейросеть
    results = model26n.track(  # задание параметров модели (yolo), передача кадра нейронке
        picture,  # входной параметр
        conf=0.5,  # порог уверенности
        classes=[0, 2, 16],  #классы: 0-человек, 2-автомобиль, 16-собака
        max_det=100,  # макс число объектов в кадре
        quantize=16,  # точность результата (16 бит на число)
        vid_stride=1,  # обрабатывает 1 из n кадров
        verbose=False,  # логировать результаты распознавания
        #nms_thresh=0.4  # порог перекрытия рамок
        persist=True,
        nms=False  # режим работы без nms (быстрее)
    )
    return results

def frame_center(boxes):   #центр bb объекта [x, y]
    center_coords = [boxes.xywh[0], boxes.xywh[1]]
    return center_coords

def get_ind_dynamic(boxes, id_tracked):   # из id_tracked по трекеру находит общий индекс в тензоре(массиве) boxes
    for i in range(len(boxes)):
        if int(boxes[i].id[0]) == id_tracked: return int(i)
    return None


try:
    if not camera1.isOpened(): raise RuntimeError("Не удалось открыть камеру")   # проверка открылась ли камера
    cv2.namedWindow("camera 1", cv2.WINDOW_AUTOSIZE)   # создание окна
    while True:
        success, frame = camera1.read()   #считывает кадр в frame
        if not success:
            print("не удалось получить кадр")
            break

        ###начало###алгоритма###
        res = track_26n(frame)[0]   #res = (1й) запредикченный кадр (формат Results)
        frame_marked = res.plot()  # разметка кадра, frame_marked - изображение (массив numpy)
        boxes = res.boxes   # данные обо всех обнаруженных объектах кадра (x1,y1,x2,y2,ID,Уверенность,Класс)
        track_ids = boxes.id if boxes is not None else None  # чек что boxes не пустой
        ids_tracked = track_ids.int().tolist() if track_ids is not None else []  # список id определенных трекером
        id_ind_dict = {}
        id_colors_dict = {}

        if ids_tracked:  # если ids_tracked не пустой
            for id_tracked in ids_tracked:  # перебираем id's от трекера
                ind_dynamic = get_ind_dynamic(boxes, id_tracked)  #находим ind_dynamic (index_dynamic) для конкретного id_tracked (в данном кадре)
                id_ind_dict[id_tracked] = ind_dynamic
                cv2.circle(
                    frame_marked,
                    center=(int((boxes.xyxy[ind_dynamic][0].item() + boxes.xyxy[ind_dynamic][2].item())) // 2, int((boxes.xyxy[ind_dynamic][1].item() + boxes.xyxy[ind_dynamic][3].item()) // 2)),  #центр bb index_dynamic
                    radius=10,
                    color=(0, 0, 255),  # BGR
                    thickness=-1
                )


        cv2.imshow("camera 1", frame_marked)   # вывод кадра
        if cv2.waitKey(1) & 0xFF == 27:   # "0xFF" отсекает лишние биты в возвращ. значении (т.е. даблчек того, что нажат именно esc)
            break   # выход по esc
        if cv2.getWindowProperty("camera 1", cv2.WND_PROP_VISIBLE) < 1:   # проверка закрыто ли окно (через крестик)
            break   # выход по закрытию окна

finally:
    camera1.release()
    cv2.destroyAllWindows()