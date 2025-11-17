import math
import random
import numpy as np
from typing import List, Tuple
import matplotlib.pyplot as plt

def euclidean_distance(point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
    """Вычисление евклидова расстояния между двумя точками"""
    return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

def total_distance(clients: List[Tuple[float, float]], centers: List[Tuple[float, float]]) -> float:
    """
    Сумма расстояний от каждого клиента до ближайшего центра
    
    Args:
        clients: список координат клиентов [(x1, y1), (x2, y2), ...]
        centers: список координат центров [(x1, y1), (x2, y2), ...]
    
    Returns:
        суммарное расстояние от клиентов до ближайших центров
    """
    total = 0.0
    for client in clients:
        min_dist = float('inf')
        for center in centers:
            dist = euclidean_distance(client, center)
            if dist < min_dist:
                min_dist = dist
        total += min_dist
    return total

def random_double(a: float, b: float) -> float:
    """Возвращает случайное число из интервала [a, b]"""
    return random.uniform(a, b)

def random_int(a: int, b: int) -> int:
    """Возвращает случайное целое из интервала [a, b]"""
    return random.randint(a, b)

def sa_facility_location(
    clients: List[Tuple[float, float]],
    k: int,
    temp: float = 100.0,
    cooling: float = 0.95,
    max_iter: int = 1000
) -> List[Tuple[float, float]]:
    """
    Имитация отжига для задачи размещения центров
    
    Args:
        clients: список координат клиентов
        k: количество центров для размещения
        temp: начальная температура
        cooling: коэффициент охлаждения
        max_iter: максимальное количество итераций
    
    Returns:
        список координат оптимально размещенных центров
    """
    # Инициализация: случайные позиции k центров
    centers = [(random_double(-10, 10), random_double(-10, 10)) for _ in range(k)]
    current_cost = total_distance(clients, centers)
    
    best_centers = centers.copy()
    best_cost = current_cost
    
    iteration = 0
    while temp > 1e-6 and iteration < max_iter:
        # Создаём кандидата: сдвигаем один случайный центр
        new_centers = centers.copy()
        idx = random_int(0, k - 1)
        
        # Случайное смещение центра
        new_x = new_centers[idx][0] + random_double(-1, 1) * temp
        new_y = new_centers[idx][1] + random_double(-1, 1) * temp
        new_centers[idx] = (new_x, new_y)
        
        new_cost = total_distance(clients, new_centers)
        
        # Критерий Метрополиса для принятия решения
        delta_cost = new_cost - current_cost
        
        if delta_cost < 0:
            # Если решение лучше, принимаем его
            centers = new_centers
            current_cost = new_cost
            if new_cost < best_cost:
                best_centers = new_centers.copy()
                best_cost = new_cost
        else:
            # Если решение хуже, принимаем с вероятностью exp(-delta_cost/temp)
            probability = math.exp(-delta_cost / temp)
            if random.random() < probability:
                centers = new_centers
                current_cost = new_cost
        
        # Охлаждение
        temp *= cooling
        iteration += 1
    
    return best_centers

def visualize_solution(
    clients: List[Tuple[float, float]],
    centers: List[Tuple[float, float]],
    title: str = "Размещение центров"
):
    """Визуализация решения"""
    plt.figure(figsize=(10, 8))
    
    # Отображаем клиентов
    client_x, client_y = zip(*clients)
    plt.scatter(client_x, client_y, c='blue', label='Клиенты', alpha=0.7, s=50)
    
    # Отображаем центры
    center_x, center_y = zip(*centers)
    plt.scatter(center_x, center_y, c='red', label='Центры', s=100, marker='X')
    
    # Соединяем клиентов с ближайшими центрами
    for client in clients:
        min_dist = float('inf')
        nearest_center = None
        for center in centers:
            dist = euclidean_distance(client, center)
            if dist < min_dist:
                min_dist = dist
                nearest_center = center
        
        plt.plot([client[0], nearest_center[0]], [client[1], nearest_center[1]], 
                'gray', alpha=0.3, linewidth=0.5)
    
    plt.title(title)
    plt.xlabel('X координата')
    plt.ylabel('Y координата')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.show()

# Пример использования
if __name__ == "__main__":
    # Создаем случайных клиентов
    random.seed(42)
    clients = [(random_double(-8, 8), random_double(-8, 8)) for _ in range(50)]
    
    # Параметры алгоритма
    k_centers = 3
    initial_temp = 100.0
    cooling_rate = 0.95
    
    print("Задача размещения центров с имитацией отжига")
    print("=" * 50)
    print(f"Количество клиентов: {len(clients)}")
    print(f"Количество центров: {k_centers}")
    print(f"Начальная температура: {initial_temp}")
    print(f"Коэффициент охлаждения: {cooling_rate}")
    
    # Запуск алгоритма
    optimal_centers = sa_facility_location(clients, k_centers, initial_temp, cooling_rate)
    
    print("\nРезультаты:")
    print(f"Найденные центры: {optimal_centers}")
    final_cost = total_distance(clients, optimal_centers)
    print(f"Суммарное расстояние: {final_cost:.2f}")
    
    # Визуализация
    visualize_solution(clients, optimal_centers, "Оптимальное размещение центров")
