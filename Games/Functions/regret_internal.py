import numpy as np
from random import random 

def getStrategyFromRegrets(N, Lipschitz_fn, mu, pastAction, strategySum, regretSum, t):
    
    strategy = np.zeros(N)
    if t == 0:
        for a in range(N):
            strategy[a] = 1/N
    else:
        for a in range(N):
            strategy[a] = mu * Lipschitz_fn(regretSum[a]) if regretSum[a] > 0 else 0
        strategy[pastAction] = 1 - sum(strategy)

    for c in range(N):
        if strategy[c] > 1:
            print("probability exceeds 1")
            break
        strategySum[c] += strategy[c]  

    return strategy, strategySum
        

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

def playWithInternalRegret(N, utils, Lipschitz_fn, mu, pastAction, strategySum, regretSum, regrets, oppAction, t):
    actionUtil = np.zeros(N)

    #Get regret-matched mixed-strategy
    strategy, strategySum = getStrategyFromRegrets(N, Lipschitz_fn, mu, pastAction, strategySum, regretSum, t )
    myAction = getAction(N, strategy)

    #Compute action utilities
    actionUtil = utils[:,oppAction]

    #Accumulate action regrets
    count = 0
    pos = myAction*(N-1)
    for j in range(N): 
        if(j != myAction):
            regrets[count + pos] += actionUtil[j] -actionUtil[myAction]
            count+=1
    presentRegrets = regrets[list(range(pos, pos+N-1))]
    
    count = 0
    for i in range(N):
        if(i == myAction):
            regretSum[i] = 0
        else:
            regretSum[i] = presentRegrets[count]/(t+1)
            count+=1

    return strategy, strategySum, regretSum, regrets, myAction

def getAverageStrategy(N, strategySum):
    avgStrategy = np.empty(N)
    normalisingSum = sum(strategySum)
    for a in range(N):
        if(normalisingSum > 0):
            avgStrategy[a] = strategySum[a] / normalisingSum
        else:
            avgStrategy[a] = 1/N
    return avgStrategy

