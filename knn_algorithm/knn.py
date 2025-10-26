import csv
import random
from typing import List, Tuple
import math
from collections import Counter

Features = List[float]
LabeledExample = Tuple[Features, int]

def load_iris_csv(path: str):
    dataset: List[LabeledExample] = []
    with open(path, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            try:
                x = [float(row[0]), float(row[1]), float(row[2]), float(row[3])]
                y = int(row[4])
            except (ValueError, IndexError):
                continue
            dataset.append((x, y))
    return dataset

#학습데이터 테스트데이터 분류
def split_train_test(dataset: List[LabeledExample]):
    random.seed(42) # 시드 설정하여 랜덤 값 고정
    indices = list(range(len(dataset)))
    train_indices = set(random.sample(indices, 100)) 
    train = [dataset[i] for i in indices if i in train_indices] 
    test = [dataset[i] for i in indices if i not in train_indices] 
    return train, test

# 학습데이터와 테스트데이터 유클리드 공식으로 거리 계산
def euclidean_distance(test_data, train_data):
    distance = 0
    for i in range(len(test_data)):
        distance += (test_data[i] - train_data[i])**2
    return math.sqrt(distance)

# KNN 알고리즘
def knn_predict(train_data: List[LabeledExample], test_features: Features, k: int):
    distances: List[Tuple[float, int]] = [] #두 데이터 사이의 거리, 라벨 저장 리스트
    
    for train_features, train_label in train_data: #테스트 데이터 한개를 학습데이터 전체를 순회하며 거리 계산
        distance = euclidean_distance(test_features, train_features) #유클리드 공식 사용하여 거리 계산
        distances.append((distance, train_label)) #거리,라벨 쌍으로 저장장

    distances.sort(key=lambda item:item[0]) #거리 순 오름차순 정렬
    k_nearest_neighbors = [label for distance, label in distances[:k]] #가장 가까운 k개의 라벨 추출
    most_common_label = Counter(k_nearest_neighbors).most_common(1)[0][0] #가장 많이 등장하는 라벨 추출

    return most_common_label

if __name__ == "__main__":
    data = load_iris_csv("iris_KNN.csv") #데이터 파일 로드
    train, test = split_train_test(data) #학습데이터 테스트데이터 분류
    k_values = [5,10,20,30] #K값 리스트
    results = [] 

    for k in k_values: #K값 별로 knn 알고리즘 실행
        correct_count = 0 
        total_count = len(test)
        for example in test:
            test_features = example[0] #테스트 데이터 값 추출   
            test_label = example[1] #테스트 데이터 라벨 추출
            predicted_label = knn_predict(train, test_features, k) #KNN 알고리즘에 학습데이터 전체, 테스트 데이터, K값 전달하여 예측 라벨 반환

            if (predicted_label == test_label): #예측 라벨과 테스트 데이터의 라벨이 같으면 성공 카운트 증가
                correct_count += 1
        
        accuracy = correct_count / total_count 
        results.append({
            "K" : k,
            "Accuracy": accuracy,
            "Correct": correct_count,
            "Total": total_count
        })

    for result in results:
        print(f"K:{result['K']:<3} | {result['Accuracy'] * 100:.2f}% | ({result['Correct']}/{result['Total']})")