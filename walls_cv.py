# walls_cv.py
# Прототип на основе OpenCV для извлечения линий стен из изображений планов помещений.
import cv2
import numpy as np
from skimage.morphology import skeletonize
from utils import resize_preserve_aspect
import math

def preprocess(img):
    # Входное изображение в формате BGR
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Контрастно ограниченное адаптивное выравнивание гистограммы (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)

    # Адаптивная пороговая обработка для бинаризации
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 25, 10)

    # Морфологическое закрытие для соединения разрывов стен
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Удаление мелких компонент (шум)
    nb_components, output, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)
    sizes = stats[1:, -1]
    min_size = max(50, int((img.shape[0]*img.shape[1]) * 0.00005))  # эвристика
    img_clean = np.zeros(output.shape, dtype=np.uint8)
    for i, sz in enumerate(sizes):
        if sz >= min_size:
            img_clean[output == i+1] = 255
    return img_clean

def skeletonize_mask(bin_mask):
    # bin_mask: значения 0/255 в формате uint8
    # Преобразуем в булеву маску: skeletonize требует 1 для переднего плана
    bw = (bin_mask > 0).astype(np.uint8)
    # skeletonize из skimage требует булеву маску
    skeleton = skeletonize(bw==1)
    sk = (skeleton.astype(np.uint8) * 255).astype('uint8')
    return sk

def detect_hough_lines(skel, min_line_len=30, max_gap=8):
    # skel: скелет в формате uint8 со значениями 0/255
    edges = skel.copy()
    # HoughLinesP требует границы; скелет уже содержит тонкие линии
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180.0, threshold=30,
                            minLineLength=min_line_len, maxLineGap=max_gap)
    if lines is None:
        return []
    # Преобразуем в список кортежей (x1,y1,x2,y2)
    segs = [tuple(map(int, l[0])) for l in lines]
    return segs

def line_length(l):
    # Вычисляет длину линии
    x1,y1,x2,y2 = l
    return math.hypot(x2-x1, y2-y1)

def angle_of_line(l):
    # Вычисляет угол наклона линии
    x1,y1,x2,y2 = l
    ang = math.degrees(math.atan2((y2-y1), (x2-x1)))
    # Нормализуем угол в диапазон -90..90
    if ang < -90: ang += 180
    if ang > 90: ang -= 180
    return ang

def merge_colinear_segments(segments, angle_tol=7.0, dist_tol=20.0):
    # Простое жадное объединение: пытаемся объединить почти коллинеарные и близкие отрезки.
    segs = segments.copy()
    merged = []
    used = [False]*len(segs)

    def point_dist(p1, p2):
        # Расстояние между двумя точками
        return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

    for i, s in enumerate(segs):
        if used[i]:
            continue
        x1,y1,x2,y2 = s
        group = [s]
        used[i] = True
        ang1 = angle_of_line(s)
        # Пытаемся поглотить другие отрезки
        for j, t in enumerate(segs):
            if used[j]:
                continue
            ang2 = angle_of_line(t)
            if abs((ang1-ang2)) <= angle_tol:
                # Проверяем близость конечных точек
                pts_s = [(x1,y1),(x2,y2)]
                xt1,yt1,xt2,yt2 = t
                pts_t = [(xt1,yt1),(xt2,yt2)]
                close = False
                for a in pts_s:
                    for b in pts_t:
                        if point_dist(a,b) <= dist_tol:
                            close = True
                            break
                    if close:
                        break
                if close:
                    group.append(t)
                    used[j] = True
        # Объединяем группу в один отрезок, проецируя конечные точки на основное направление группы
        all_pts = []
        for (ax1,ay1,ax2,ay2) in group:
            all_pts.append((ax1,ay1))
            all_pts.append((ax2,ay2))
        # Выбираем самую удаленную пару как конечные точки объединенного отрезка
        maxd = 0
        a_pt = all_pts[0]
        b_pt = all_pts[0]
        for p in all_pts:
            for q in all_pts:
                d = point_dist(p,q)
                if d > maxd:
                    maxd = d
                    a_pt = p
                    b_pt = q
        merged.append((int(a_pt[0]), int(a_pt[1]), int(b_pt[0]), int(b_pt[1])))
    return merged

def segments_to_walls(segments, scale=1.0):
    # Преобразует отрезки в структуру стен
    walls = []
    wid = 1
    for s in segments:
        x1,y1,x2,y2 = s
        # Преобразуем координаты обратно к исходному масштабу, если требуется
        if scale != 1.0:
            x1 = int(round(x1/scale))
            y1 = int(round(y1/scale))
            x2 = int(round(x2/scale))
            y2 = int(round(y2/scale))
        walls.append({
            "id": f"w{wid}",
            "points": [[x1, y1], [x2, y2]]
        })
        wid += 1
    return walls

def process_image_file(path, max_dim=1600):
    # Загружаем изображение
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    img_small, scale = resize_preserve_aspect(img, max_dim=max_dim)
    bin_mask = preprocess(img_small)
    sk = skeletonize_mask(bin_mask)
    # Опционально: сохраняем отладочные изображения:
    # cv2.imwrite('debug_mask.png', bin_mask)
    # cv2.imwrite('debug_skel.png', sk)
    segments = detect_hough_lines(sk, min_line_len=25, max_gap=10)
    # Фильтруем короткие отрезки
    segments = [s for s in segments if line_length(s) >= 20]
    merged = merge_colinear_segments(segments, angle_tol=7.0, dist_tol=18.0)
    walls = segments_to_walls(merged, scale=scale)
    result = {
        "meta": {"source": path},
        "walls": walls
    }
    return result
