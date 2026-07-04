import numpy as np
from Games.Functions.ficplay import getFicStrategy, getLogitFicStrategy
from Games.Functions.regret_internal import playWithInternalRegret
from Games.Functions.regret import playWithExternalRegret
from Games.Functions.hannan import distFromHannanSet, calculateDeviationFactor
from Games.Functions.regret_swap import playWithSwapRegret

#Player 1 uses Regret Matching while Player 2 uses Fictitious Play

def ficVsRegret(N, util1, util2, Lipschitz_fn, iter, action1, strategySum1, regretSum1, regrets1, action2, frequency1, frequency2, isLogit, hSet, isInternal= True, eps=1):

    gamePlay = np.zeros((N, N))
    distFromH = np.zeros(iter)
    dFactor = np.zeros(iter)
    M = util1.max() - util1.min()
    mu = 1/(Lipschitz_fn(M) + (N-1))
    
    if isLogit and isInternal:
        for i in range(iter):
            strategy1, strategySum1, regretSum1, regrets1, action1 = playWithInternalRegret(N, util1, Lipschitz_fn, mu, action1, strategySum1, regretSum1, regrets1, action2, i )
            action2, strategy2, frequency1, frequency2 = getLogitFicStrategy(N, util2, action1, frequency1, frequency2, eps)
            gamePlay[action1, action2] += 1

            joinDist = gamePlay/(i+1)
            distFromH[i] = distFromHannanSet(N, joinDist, util1, util2, hSet)
            if distFromH[i] == 0 and joinDist.tolist() not in hSet:
                #hSet.append(joinDist.tolist())
                print("added to Hannan set: ", joinDist)

            dFactor[i] = calculateDeviationFactor(N,joinDist, util1, util2)
                
    elif isInternal:
        for i in range(iter):
            strategy1, strategySum1, regretSum1, regrets1, action1 = playWithInternalRegret(N, util1, Lipschitz_fn, mu, action1, strategySum1, regretSum1, regrets1, action2, i )
            action2, strategy2, frequency1, frequency2 = getFicStrategy(N, util2, action1, frequency1, frequency2)
            gamePlay[action1, action2] += 1

            joinDist = gamePlay/(i+1)
            distFromH[i] = distFromHannanSet(N, joinDist, util1, util2, hSet)
            if distFromH[i] == 0 and joinDist.tolist() not in hSet:
                hSet.append(joinDist.tolist())
                print("added to Hannan set: ", joinDist)

            dFactor[i] = calculateDeviationFactor(N,joinDist, util1, util2)

    elif isLogit:
        for i in range(iter):
            strategy1, strategySum1, regretSum1, action1 = playWithExternalRegret(N, Lipschitz_fn, util1, strategySum1, regretSum1, action2)
            action2, strategy2, frequency1, frequency2 = getLogitFicStrategy(N, util2, action1, frequency1, frequency2, eps)
            
            joinDist = gamePlay/(i+1)
            distFromH[i] = distFromHannanSet(N, joinDist, util1, util2, hSet)
            if distFromH[i] == 0 and joinDist.tolist() not in hSet:
                hSet.append(joinDist.tolist())
                print("added to Hannan set: ", joinDist)

            dFactor[i] = calculateDeviationFactor(N,joinDist, util1, util2)

    else:
        for i in range(iter):
            strategy1, strategySum1, regretSum1, action1 = playWithExternalRegret(N, Lipschitz_fn, util1, strategySum1, regretSum1, action2)
            action2, strategy2, frequency1, frequency2 = getFicStrategy(N, util2, action1, frequency1, frequency2)
            gamePlay[action1, action2] += 1
            
            joinDist = gamePlay/(i+1)
            distFromH[i] = distFromHannanSet(N, joinDist, util1, util2, hSet)
            if distFromH[i] == 0 and joinDist.tolist() not in hSet:
                hSet.append(joinDist.tolist())
                print("added to Hannan set: ", joinDist)

            dFactor[i] = calculateDeviationFactor(N,joinDist, util1, util2)

    return gamePlay/iter, distFromH, hSet, dFactor


def regretVsRegret(N, util1, util2, Lipschitz_fn1, Lipschitz_fn2, iter, action1, strategySum1, regretSum1, regrets1, action2, strategySum2, regretSum2, regrets2, isAsym, hSet):

    gamePlay = np.zeros((N, N))
    distFromH = np.zeros(iter)
    dFactor = np.zeros(iter)

    M = util1.max() - util1.min()
    mu1 = 1/(Lipschitz_fn1(M) + (N-1))
    if isAsym:
        M = util2.max() - util2.min()
    mu2 = 1/(Lipschitz_fn2(M) + (N-1)) 

    for i in range(iter):
        strategy1, strategySum1, regretSum1, regrets1, action1 = playWithInternalRegret(N, util1, Lipschitz_fn1, mu1, action1, strategySum1, regretSum1, regrets1, action2, i )
        strategy2, strategySum2, regretSum2, regrets2, action2 = playWithInternalRegret(N, util2, Lipschitz_fn2, mu2, action2, strategySum2, regretSum2, regrets2, action1, i )
        gamePlay[action1, action2] += 1
        
        joinDist = gamePlay/(i+1)
        distFromH[i] = distFromHannanSet(N, joinDist, util1, util2, hSet)
        if distFromH[i] == 0 and joinDist.tolist() not in hSet:
            #hSet.append(joinDist.tolist())
            print("added to Hannan set: ", joinDist)

        dFactor[i] = calculateDeviationFactor(N,joinDist, util1, util2)
    
    return gamePlay/iter, distFromH, hSet, dFactor

def internalVsExternalRegret(N, util1, util2, Lipschitz_fn1, Lipschitz_fn2, iter, action1, strategySum1, regretSum1, regrets1, action2, strategySum2, regretSum2, hSet):
    
    gamePlay = np.zeros((N, N))
    distFromH = np.zeros(iter)
    dFactor = np.zeros(iter)
    M = util1.max() - util1.min()
    mu = 1/(Lipschitz_fn1(M) + (N-1))

    for i in range(iter):
        strategy1, strategySum1, regretSum1, regrets1, action1 = playWithInternalRegret(N, util1, Lipschitz_fn1, mu, action1, strategySum1, regretSum1, regrets1, action2, i )
        strategy2, strategySum2, regretSum2, action2 = playWithExternalRegret(N, Lipschitz_fn2, util2, strategySum2, regretSum2, action1)
        gamePlay[action1, action2] += 1
        
        joinDist = gamePlay/(i+1)
        distFromH[i] = distFromHannanSet(N, joinDist, util1, util2, hSet)
        if distFromH[i] == 0 and joinDist.tolist() not in hSet:
            hSet.append(joinDist.tolist())
            print("added to Hannan set: ", joinDist)

        dFactor[i] = calculateDeviationFactor(N,joinDist, util1, util2)
        
    return gamePlay/iter, distFromH, hSet, dFactor

def regretVsRegretExternal(N, util1, util2, Lipschitz_fn1, Lipschitz_fn2, iter, action1, strategySum1, regretSum1, action2, strategySum2, regretSum2, hSet):
    
    gamePlay = np.zeros((N, N))
    distFromH = np.zeros(iter)
    dFactor = np.zeros(iter)

    for i in range(iter):
        strategy1, strategySum1, regretSum1, action1 = playWithExternalRegret(N, Lipschitz_fn1, util1, strategySum1, regretSum1, action2)
        strategy2, strategySum2, regretSum2, action2 = playWithExternalRegret(N, Lipschitz_fn2, util2, strategySum2, regretSum2, action1)
        gamePlay[action1, action2] += 1
        
        joinDist = gamePlay/(i+1)
        distFromH[i] = distFromHannanSet(N, joinDist, util1, util2, hSet)
        if distFromH[i] == 0 and joinDist.tolist() not in hSet:
            hSet.append(joinDist.tolist())
            print("added to Hannan set: ", joinDist)

        dFactor[i] = calculateDeviationFactor(N,joinDist, util1, util2)

    return gamePlay/iter, distFromH, hSet, dFactor

def regretVsRegretSwap(N, util1, util2, Lipschitz_fn1, Lipschitz_fn2, iter, action1, strategySums1, regretSums1, action2, strategySums2, regretSums2, hSet, i):
    
    gamePlay = np.zeros((N, N))
    distFromH = np.zeros(iter)
    dFactor = np.zeros(iter)

    for i in range(iter):
        strategy1, strategySums1, regretSums1, action1 = playWithSwapRegret(N, Lipschitz_fn1, util1, strategySums1, regretSums1, action2)
        strategy2, strategySums2, regretSums2, action2 = playWithSwapRegret(N, Lipschitz_fn2, util2, strategySums2, regretSums2, action1)
        gamePlay[action1, action2] += 1

        joinDist = gamePlay/(i+1)
        distFromH[i] = distFromHannanSet(N, joinDist, util1, util2, hSet)
        if distFromH[i] == 0 and joinDist.tolist() not in hSet:
            hSet.append(joinDist.tolist())
            print("added to Hannan set: ", joinDist)

        dFactor[i] = calculateDeviationFactor(N,joinDist, util1, util2)

    return gamePlay/iter, distFromH, hSet, dFactor

def regretSwapVsficPlay(N, util1, util2, Lipschitz_fn, iter, action1, strategySums1, regretSums1, action2, frequency1, frequency2, hSet):
    
    gamePlay = np.zeros((N, N))
    distFromH = np.zeros(iter)
    dFactor = np.zeros(iter)

    for i in range(iter):
        strategy1, strategySums1, regretSums1, action1 = playWithSwapRegret(N, Lipschitz_fn, util1, strategySums1, regretSums1, action2)
        action2, strategy2, frequency1, frequency2 = getFicStrategy(N, util2, action1, frequency1, frequency2)
        gamePlay[action1, action2] += 1
            
        joinDist = gamePlay/(i+1)
        distFromH[i] = distFromHannanSet(N, joinDist, util1, util2, hSet)
        if distFromH[i] == 0 and joinDist.tolist() not in hSet:
            hSet.append(joinDist.tolist())
            print("added to Hannan set: ", joinDist)

        dFactor[i] = calculateDeviationFactor(N,joinDist, util1, util2)

    return gamePlay/iter, distFromH, hSet, dFactor