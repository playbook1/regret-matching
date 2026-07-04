import numpy as np
from random import random

#oppStrategy = [0.4, 0.3, 0.3]
#utils = np.array([[0, -1], [1,-100]])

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

def updateBelief(N, oppAction, oppFrequency):
    belief = np.zeros(N)
    oppFrequency[oppAction] += 1
    normalisingSum = sum(oppFrequency)

    for i in range(N):
        belief[i] = oppFrequency[i]/normalisingSum
    return belief, oppFrequency


def getFicStrategy(N, utils, oppAction, oppFrequency, myFrequency):
    belief, oppFrequency = updateBelief(N, oppAction, oppFrequency)
    myAction = np.argmax(np.sum(np.multiply(belief, utils), axis = 1))

    myFrequency[myAction] += 1
    myStrategy = getAvgFictStrategy(myFrequency)

    return myAction, myStrategy, oppFrequency, myFrequency

def getLogitFicStrategy(N, utils, oppAction, oppFrequency, myFrequency, eps):
    belief, oppFrequency = updateBelief(N, oppAction, oppFrequency)
    mypayoffs = np.sum(np.multiply(belief, utils), axis = 1)
    logit_payoffs = np.exp(np.divide(mypayoffs, eps))
    myStrategy = logit_payoffs/np.sum(logit_payoffs)
    myAction = getAction(N, myStrategy)
    myFrequency[myAction] += 1
    avgStrategy = getAvgFictStrategy(myFrequency)

    return myAction, avgStrategy, oppFrequency, myFrequency


def getAvgFictStrategy(myFrequency):
    normalisingSum = sum(myFrequency)
    return myFrequency / normalisingSum


