import numpy as np
from random import random

N = 3
#oppStrategy = [0.4, 0.3, 0.3]

def getOpponentAction(strategy):
    r = random()
    i = 0
    cumulativeProbability = 0
    while i < (N-1):
        cumulativeProbability += strategy[i]
        if r < cumulativeProbability:
            break
        i+=1
    return i

def updateBelief(oppAction, oppFrequency):
    belief = np.zeros(N)
    oppFrequency[oppAction] += 1
    normalisingSum = sum(oppFrequency)

    for i in range(N):
        belief[i] = oppFrequency[i]/normalisingSum
    return belief, oppFrequency


def getFicStrategy(oppAction, oppFrequency, myFrequency):
    utils = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
    belief, oppFrequency = updateBelief(oppAction, oppFrequency)
    myAction = np.argmax(np.sum(np.multiply(belief, utils), axis = 1))
    myFrequency[myAction] += 1
    return myAction, belief, oppFrequency, myFrequency


def getAvgFictStrategy(myFrequency):
    normalisingSum = sum(myFrequency)
    return myFrequency / normalisingSum

def train_fict(iter, oppStrategy, oppFrequency, myFrequency):
    for a in range(iter):
        opp = getOpponentAction(oppStrategy)
        myact, belief, oppFrequency, myFrequency = getFicStrategy(opp, oppFrequency, myFrequency)
        myFrequency[myact] += 1
    myStrategy = getAvgFictStrategy(myFrequency)
    return myStrategy, myFrequency, belief, oppFrequency

#train(10000, oppStrategy)
