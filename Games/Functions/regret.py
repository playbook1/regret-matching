import numpy as np
from random import random 

def getStrategy(N, strategySum, regretSum, Lipschitz_fn):
    strategy = np.zeros(N)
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
        
#getStrategy(strategy, strategySum, regretSum)   

def getAction(N, strategy):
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

def playWithExternalRegret(N, Lipschitz_fn, utils, strategySum, regretSum, oppAction, myAction = 0, isSwap = 0):
    actionUtil = np.zeros(N)

    #Get regret-matched mixed-strategy actions
    strategy, strategySum = getStrategy(N, strategySum, regretSum, Lipschitz_fn)
    if isSwap == 0:
        myAction = getAction(N, strategy)
    #Compute action utilities
    actionUtil = utils[:,oppAction]
    #Accumulate action regrets
    for j in range(N): 
        regretSum[j] += actionUtil[j] -actionUtil[myAction]
    return strategy, strategySum, regretSum, myAction

def getAverageStrategy(N, strategySum):
    avgStrategy = np.empty(N)
    normalisingSum = sum(strategySum)
    for a in range(N):
        if(normalisingSum > 0):
            avgStrategy[a] = strategySum[a] / normalisingSum
        else:
            avgStrategy[a] = 1/N
    return avgStrategy

