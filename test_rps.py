import numpy as np
import matplotlib.pyplot as plt

from Games.Functions.play import ficVsRegret, regretVsRegret, internalVsExternalRegret, regretVsRegretExternal, regretVsRegretSwap, regretSwapVsficPlay
from Games.Functions.hannan import distFromHannanSet, doesBelongToHannanSet, getEuclideanDist, getHannanSet
from Games.Functions.helper import getTable

def cube(x):
    return x**3

def power4(x):
    return x**4

def id(x):
    return x

def square(x):
    return x**2

def initialise(N = 3, T=1000):
    global st1, st2, stSum1, stSum2, regSum1, regSum2, f1, f2, reg1, reg2, stSums1, stSums2, regSums1, regSums2
    
    stSum1 = np.zeros(N)
    regSum1 = np.zeros(N)

    stSum2 = np.zeros(N)
    regSum2 = np.zeros(N)

    f1 = np.zeros(N)
    f2 = np.zeros(N)

    reg1 = np.zeros(N*(N-1))
    reg2 = np.zeros(N*(N-1))

    stSums1 = np.zeros((N,N))
    regSums1 = np.zeros((N,N))
    
    stSums2 = np.zeros((N,N))
    regSums2 = np.zeros((N,N))

#Rock paper scissors
N = 3
u = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
T = 10000

x1 = np.array([[0,1/6,1/6],[1/6,0,1/6],[1/6,1/6,0]]) #not CE
x2 = np.ones((3,3))/9
doesBelongToHannanSet(N, x1, u, u) #true. Similarly, all 1/9 is also true.

hSet = getHannanSet(N, u, u, 10, 1000)
hSet.append(x1.tolist())
hSet.append(x2.tolist())

initialise(N, T)
q,d, hSet, dfactor = ficVsRegret(N, u, u, id, T, 1, stSum1, regSum1, reg1, 1, f1, f2, False, hSet) #converges to 1/9 joint dist
doesBelongToHannanSet(N, q, u, u) #false

initialise(N, T)
q,d, hSet, dfactor = ficVsRegret(N, u, u, cube, T, 1, stSum1, regSum1, reg1, 1, f1, f2, False, hSet) #almost converges to 1/9 joint dist, takes longer time
doesBelongToHannanSet(N, q, u, u) #false
getEuclideanDist(q,x2) #0.082

initialise(N, T)
q,d, hSet, dfactor = regretVsRegret(N, u, u, square, cube, T, 1, stSum1, regSum1, reg1, 1, stSum2, regSum2, reg2, False, hSet) # id vs id converges. sq vs cube almost convergence.
doesBelongToHannanSet(N, q, u, u) # false
getEuclideanDist(q,x2) #0.022

initialise(N, T)
q, d, hSet, dfactor = ficVsRegret(N, u, u, id, T, 1, stSum1, regSum1, reg1, 1, f1, f2, True, hSet, True, 0.1) #converges
doesBelongToHannanSet(N, q, u, u) #false
getEuclideanDist(q,x2) # 0.0135

initialise(N, T)
q, d, hSet, dfactor = internalVsExternalRegret(N, u, u, id, id, T, 1, stSum1, regSum1, reg1, 1, stSum2, regSum2, hSet) #converges 
doesBelongToHannanSet(N, q, u, u) # false
getEuclideanDist(q,x1) #0.0215

initialise(N, T)
q ,d, hSet, dfactor = ficVsRegret(N, u, u, id, T, 1, stSum1, regSum1, reg1, 1, f1, f2, False, hSet, False) #converges to a 0 diagonal, 1/6 otherwise
doesBelongToHannanSet(N, q, u, u) #false
getEuclideanDist(q,x1) #0.0016

initialise(N,T)
q, d, hSet, dfactor = regretVsRegretExternal(N, u, u, id, id, T, 0, stSum1, regSum1, 2, stSum2, regSum2, hSet) #converges close to x1
getEuclideanDist(q,x1) #0.0013

initialise(N,T)
q, d, hSet, dfactor = regretVsRegretSwap(N, u, u, id, id, T, 0, stSums1, regSums1, 0, stSums2, regSums2, hSet )
getEuclideanDist(q,x1)

initialise(N,T)
q, d, hSet, dfactor = regretSwapVsficPlay(N, u, u, id, T, 0, stSums1, regSums1, 0, f1, f2, hSet)
getEuclideanDist(q,x1)

plt.plot(dfactor, label = "Error term")
plt.plot(d, label = "distance from H-set")
plt.legend(loc="upper right")
plt.title("rock-paper-scissors \n swap regret vs swap regret", fontsize=8)
txt = "$q_T$ when T = "+ str(T) + "\n" + getTable(q)
plt.text(65000, 1.2, txt, style='italic',
        bbox={'facecolor': 'whitesmoke'}, fontsize = 8)
plt.xlabel("T")
plt.show()