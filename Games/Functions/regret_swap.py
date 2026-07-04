import numpy as np
from random import random 
from Games.Functions.regret import playWithExternalRegret

def playWithSwapRegret(N, Lipschitz_fn, utils, strategySums, regretSums, oppAction):

    strategies = np.zeros((N, N))
    for i in range(N):
        strategies[i], strategySums[i], regretSums[i], action_i = playWithExternalRegret(N, Lipschitz_fn, utils, strategySums[i], regretSums[i],oppAction, i, 1 )
    eigenvalues, eigenvectors = np.linalg.eig(strategies.transpose())
    idx = np.argmin(np.abs(eigenvalues - 1))
    w = (np.real(eigenvectors[:, idx])).transpose()
    myStrategy = w/np.sum(w)
    myAction = getAction(N, myStrategy)
    return myStrategy, strategySums, regretSums, myAction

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
