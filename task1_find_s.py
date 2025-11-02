# Task 1: FIND-S algorithm (most specific hypothesis)
# Small boolean/categorical example. No external libs required.

def find_s(examples):
    n = len(examples[0][0])
    hypothesis = ['ϕ'] * n
    for x, label in examples:
        if label == 'Yes':
            for i, val in enumerate(x):
                if hypothesis[i] == 'ϕ':
                    hypothesis[i] = val
                elif hypothesis[i] != val:
                    hypothesis[i] = '?'
    return hypothesis

if __name__ == "__main__":
    # Example dataset (Sky, AirTemp, Humidity, Wind, Water, Forecast)
    dataset = [
        (["Sunny","Warm","Normal","Strong","Warm","Same"], "Yes"),
        (["Sunny","Warm","High","Strong","Warm","Same"], "Yes"),
        (["Rainy","Cold","High","Strong","Warm","Change"], "No"),
        (["Sunny","Warm","High","Strong","Cool","Change"], "Yes"),
    ]
    h = find_s(dataset)
    print("Most specific hypothesis (FIND-S):", h)
