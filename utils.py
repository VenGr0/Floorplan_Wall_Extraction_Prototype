# utils.py
# Вспомогательные функции для обработки изображений
import numpy as np
import cv2

def resize_preserve_aspect(img, max_dim=1600):
    # Масштабирует изображение, сохраняя соотношение сторон
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img, 1.0
    scale = max_dim / float(max(h, w))
    new_w, new_h = int(w*scale), int(h*scale)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img_resized, scale

def bbox_from_line(p1, p2, pad=2):
    # Вычисляет ограничивающий прямоугольник вокруг линии
    x1, y1 = p1
    x2, y2 = p2
    xmin = min(x1, x2) - pad
    ymin = min(y1, y2) - pad
    xmax = max(x1, x2) + pad
    ymax = max(y1, y2) + pad
    return int(xmin), int(ymin), int(xmax), int(ymax)
