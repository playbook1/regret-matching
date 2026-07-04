import numpy as np
from random import random, choices, choice, uniform
import sys

def getCorrelatedActions(N, jointDist):
    #returns N random actions according to the jointDist
    r = random()
    print(r)
    i = 0
    j = 0
    isBroken = False
    cumulativeProbability = 0
    for i in range(N):
        for j in range(N):
            cumulativeProbability += jointDist[i,j]
            print(i, j, cumulativeProbability)
            if(r < cumulativeProbability):
                isBroken = True
                break
        if isBroken:
            break
    return i,j


#def dist_to_Hannan_set(a,z):
    #for each prob dist z from the random set
        # calculate the payoff if both played the mixed strategy z
        #for each pure action for p1
            # calculate the payoff if p1 played a different pure strategy while p2 plays z
            # if this payoff > payoff(z)
                # does not belong to Hannan set.
        # if belongs to Hannan set
            #calculate the distance between 
        
def doesBelongToHannanSet(N, q, util1, util2, e=0):
    for a_ in range(N):
        expUtil1 = 0
        expUtil2 = 0
        deviatedUtil1 = 0
        deviatedUtil2 = 0

        for a1 in range(N):
            for a2 in range(N):
                expUtil1 += q[a1, a2] * util1[a1, a2]
                expUtil2 += q[a1, a2] * util2[a2, a1]
                deviatedUtil1 += q[a1, a2] * util1[a_,a2]
                deviatedUtil2 += q[a1, a2] * util2[a_,a1]
                #print(" d1: " + str(deviatedUtil1) + " d2: "+ str(deviatedUtil2) + " eu1: "+ str(expUtil1) + " eu2: "+ str(expUtil2))
                
        if deviatedUtil1 > expUtil1 + e or deviatedUtil2 > expUtil2 + e:
            return False
    return True

#doesBelongToHannanSet(N, a, u, u)

def getEuclideanDist(a, b):
    return np.linalg.norm(a-b)


def distOld(N, p, util1, util2, setSize, e=0):
    
    pointsInTheSet = 0
    if doesBelongToHannanSet(N, p, util1, util2):
        return 0, 1

    min = sys.maxsize
    for i in range(setSize):
        point = np.random.dirichlet(np.ones(N*N),size=1).reshape((N,N))
        if doesBelongToHannanSet(N, point, util1, util2, e):
            pointsInTheSet += 1
            dist = getEuclideanDist(p, point)
            if dist < min:
                min = dist
    return min, pointsInTheSet

def calculateDistFromHannanSet(N, p, util1, util2, setSize, maxiter=0, e=0):
    if doesBelongToHannanSet(N, p, util1, util2):
        return 0

    hSet = getHannanSet(N, util1, util2, setSize, maxiter, e)

    if len(hSet) == 0 : 
        return -1

    min = sys.maxsize
    for h in hSet:
        dist = getEuclideanDist(p, h)
        if dist < min:
            min = dist
    return min

def distFromHannanSet(N, p, util1, util2, hSet):
    if doesBelongToHannanSet(N, p, util1, util2):
        return 0

    if len(hSet) == 0 : 
        return -1
    
    min = sys.maxsize
    for h in hSet:
        dist = getEuclideanDist(p, h)
        if dist < min:
            min = dist
    return min

def getHannanSet(N, util1, util2, setSize, maxiter=0, e=0):
    pointsInTheSet = 0
    iter = 0
    hannanSet = []
    sampleSet = getAllPurePoints(N)

    for pure in sampleSet:
        if doesBelongToHannanSet(N, np.array(pure), util1, util2, e):
            pointsInTheSet += 1
            hannanSet.append(pure)
        iter += 1


    while pointsInTheSet < setSize:
        #point = np.random.dirichlet(np.ones(N*N),size=1).reshape((N,N))
        point = getRandomPoint(N)

        if point not in sampleSet and doesBelongToHannanSet(N, np.array(point), util1, util2, e):
            pointsInTheSet += 1
            hannanSet.append(point)
            
        iter += 1
        if maxiter!=0 and iter == maxiter:
            break
    return hannanSet


def getRandomPoint(N):
    point = np.zeros((N,N))
    sum = 0

    for i in range(N):
        for j in range(N):
            p = uniform(0,1)
            rand = choices([0,p], cum_weights = [25,75])
            point[i,j] = rand[0]
            sum += rand[0]
    if sum == 0:
        point = np.random.dirichlet(np.ones(N*N),size=1).reshape((N,N))
    else: 
        point = point/sum   

    total = np.sum(point)
    if total != 1:
        diff = 1 - total
        for i in range(N):
            for j in range(N):
                if point[i,j] != 0:
                    point[i,j] += diff
                    return point.tolist()

    return point.tolist()

def getAllPurePoints(N):
    pureSet = []
    
    for i in range(N):
        for j in range(N): 
            p = np.zeros((N,N))
            p[i,j] = 1
            pureSet.append(p.tolist())
    return pureSet

def calculateDeviationFactor(N, p, u1, u2):
    maxDeviation = 0
    for a_ in range(N):
        expUtil1 = 0
        expUtil2 = 0
        deviatedUtil1 = 0
        deviatedUtil2 = 0

        for a1 in range(N):
            for a2 in range(N):
                expUtil1 += p[a1, a2] * u1[a1, a2]
                expUtil2 += p[a1, a2] * u2[a2, a1]
                deviatedUtil1 += p[a1, a2] * u1[a_,a2]
                deviatedUtil2 += p[a1, a2] * u2[a_,a1]
                #print(" d1: " + str(deviatedUtil1) + " d2: "+ str(deviatedUtil2) + " eu1: "+ str(expUtil1) + " eu2: "+ str(expUtil2))
        
        diff1 = deviatedUtil1 - expUtil1
        diff2 = deviatedUtil2 - expUtil2

        diff = max(diff1, diff2)
        if max(0, diff) > maxDeviation:
            maxDeviation = diff # careful with this one

        #print(diff1, diff2, diff, maxDeviation)
    return maxDeviation


    



# c = 0
# max = 0
# for ind, val in enumerate(h):
#     if np.sum(val) != 1:
#         c += 1
#         d = abs(1-np.sum(val))
#         if(d > max):
#             max = d
#         print(c, ind)
# print(d)

# N = 3
# u = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
# h = getHannanSet(N, u, u, 10000, 100000)
# doesBelongToHannanSet(3, np.array(h[0]), u, u)



        