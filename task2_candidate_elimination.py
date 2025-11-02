# Task 2: Candidate-Elimination algorithm (simple educational implementation)
# For small categorical domains.

from copy import deepcopy

def is_consistent(h, x, label):
    # h: hypothesis list, x: example attributes
    if label == "Yes":
        for hi, xi in zip(h, x):
            if hi != "?" and hi != xi:
                return False
        return True
    else:
        # negative example: h must not cover x
        for hi, xi in zip(h, x):
            if hi != "?" and hi != xi:
                return True
        return False

def generalize_s(s, x):
    new = s.copy()
    for i in range(len(s)):
        if new[i] == 'ϕ':
            new[i] = x[i]
        elif new[i] != x[i]:
            new[i] = '?'
    return new

def specialize_g(g, x, domains):
    results = []
    for i in range(len(g)):
        if g[i] == '?':
            for val in domains[i]:
                if val != x[i]:
                    new = g.copy()
                    new[i] = val
                    results.append(new)
        elif g[i] != 'ϕ':
            # if g[i] equals x[i], we can set it to ϕ (most specific) -- educational only
            if g[i] == x[i]:
                new = g.copy()
                new[i] = 'ϕ'
                results.append(new)
    return results

def candidate_elimination(examples, domains):
    n = len(domains)
    S = [['ϕ']*n]
    G = [['?']*n]
    for x,label in examples:
        if label == "Yes":
            G = [g for g in G if is_consistent(g, x, "Yes")]
            newS = []
            for s in S:
                if is_consistent(s, x, "Yes"):
                    newS.append(s)
                else:
                    newS.append(generalize_s(s, x))
            S = newS
            # remove hypotheses in S that are more general than some other in S (optional)
        else:
            S = [s for s in S if not is_consistent(s, x, "Yes")]
            newG = []
            for g in G:
                if not is_consistent(g, x, "Yes"):
                    specs = specialize_g(g, x, domains)
                    for spec in specs:
                        newG.append(spec)
                else:
                    newG.append(g)
            G = newG
    return S, G

if __name__ == "__main__":
    domains = [
        ["Sunny","Rainy"],
        ["Warm","Cold"],
        ["Normal","High"],
    ]
    examples = [
        (["Sunny","Warm","Normal"], "Yes"),
        (["Sunny","Warm","High"], "No"),
        (["Rainy","Cold","High"], "Yes"),
    ]
    S, G = candidate_elimination(examples, domains)
    print("S (specific boundary):", S)
    print("G (general boundary):", G)
