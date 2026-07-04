import numpy as np
from random import random 

# ROCK = 1
# PAPER = 2
# SCISSORS = 3
N = 3

def initialise():
    global N
    N = 3

def getStrategy(strategy, strategySum, regretSum):
    normalisingSum = 0
    for a in range(N):
        strategy[a] = regretSum[a] if regretSum[a] > 0 else 0
        normalisingSum += strategy[a]
    
    for b in range(N):
        if normalisingSum > 0:
            strategy[b] /= normalisingSum
        else:
            strategy[b] = 1/N
        strategySum[b] += strategy[b]
    return strategy, strategySum
        
#getStrategy(strategy, strategySum, regretSum)   

def getAction(strategy):
    r = random()
    i = 0
    cumulativeProbability = 0
    while i < (N-1):
        cumulativeProbability += strategy[i]
        if r < cumulativeProbability:
            break
        i+=1
    return i

#getAction(opponentStrategy)

def train(iter, strategy, strategySum, regretSum, opponentStrategy):
    actionUtil = np.zeros(N)
    for i in range(iter):

        #Get regret-matched mixed-strategy actions
        strategy, strategySum = getStrategy(strategy, strategySum, regretSum)
        myAction = getAction(strategy)
        otherAction = getAction(opponentStrategy)

        #Compute action utilities
        actionUtil[otherAction] = 0
        actionUtil[0 if otherAction == N-1 else otherAction + 1] = 1
        actionUtil[N-1 if otherAction == 0 else otherAction - 1] = -1

        #Accumulate action regrets
        for j in range(N): 
            regretSum[j] += actionUtil[j] -actionUtil[myAction]
    return strategy, strategySum, regretSum

def getAverageStrategy(strategySum):
    avgStrategy = np.empty(N)
    normalisingSum = sum(strategySum)
    for a in range(N):
        if(normalisingSum > 0):
            avgStrategy[a] = strategySum[a] / normalisingSum
        else:
            avgStrategy[a] = 1/N
    return avgStrategy
   
def getGeneralisedStrategy(strategy, strategySum, regretSum, Lipschitz_fn):
    normalisingSum = 0
    for a in range(N):
        strategy[a] = Lipschitz_fn(regretSum[a]) if regretSum[a] > 0 else 0
        normalisingSum += strategy[a]
    
    for b in range(N):
        if normalisingSum > 0:
            strategy[b] /= normalisingSum
        else:
            strategy[b] = 1/N
        strategySum[b] += strategy[b]
    return strategy, strategySum

def train_generalised(iter, strategy, strategySum, regretSum, opponentStrategy, Lipschitz_fn):
    actionUtil = np.zeros(N)
    for i in range(iter):

        #Get regret-matched mixed-strategy actions
        strategy, strategySum = getGeneralisedStrategy(strategy, strategySum, regretSum, Lipschitz_fn)
        myAction = getAction(strategy)
        otherAction = getAction(opponentStrategy)

        #Compute action utilities
        actionUtil[otherAction] = 0
        actionUtil[0 if otherAction == N-1 else otherAction + 1] = 1
        actionUtil[N-1 if otherAction == 0 else otherAction - 1] = -1

        #Accumulate action regrets
        for j in range(N): 
            regretSum[j] += actionUtil[j] -actionUtil[myAction]
    return strategy, strategySum, regretSum
