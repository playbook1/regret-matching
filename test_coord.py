import numpy as np
import matplotlib.pyplot as plt

from Games.Functions.play import ficVsRegret, regretVsRegret, internalVsExternalRegret, regretVsRegretExternal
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

def initialise(N = 3, T=10000):
    global st1, st2, stSum1, stSum2, regSum1, regSum2, f1, f2, reg1, reg2
    
    stSum1 = np.zeros(N)
    regSum1 = np.zeros(N)

    stSum2 = np.zeros(N)
    regSum2 = np.zeros(N)

    f1 = np.zeros(N)
    f2 = np.zeros(N)

    reg1 = np.zeros(N*(N-1))
    reg2 = np.zeros(N*(N-1))

#Driving game
N = 2
u = np.array([[1, -1], [-1, 1]])
T = 2000

x1 = np.array([[1,0],[0,0]])
x2 = np.array([[0,0],[0,1]])

hSet = getHannanSet(N, u, u, 100, 100000)


initialise(N, T)
q, d, hSet, dfactor = ficVsRegret(N, u, u, id, T, 0, stSum1, regSum1, reg1, 1, f1, f2, False, hSet) #converges to LL or RR
doesBelongToHannanSet(N, q, u, u) #true

initialise(N, T)
q, d, hSet, dfactor = ficVsRegret(N, u, u, cube, T, 1, stSum1, regSum1, reg1, 1, f1, f2, False, hSet) #converges
doesBelongToHannanSet(N, q, u, u) #true
distFromHannanSet(N, q ,u, u, 1000000) #0

initialise(N, T)
q,d,hSet, dfactor = ficVsRegret(N, u, u, power4, T, 0, stSum1, regSum1, reg1, 0, f1, f2, True, hSet, True, 0.034) # converges
doesBelongToHannanSet(N, q, u, u) #true
distFromHannanSet(N, q ,u, u, 1000000) #0

initialise(N, T)
q,d,hSet, dfactor = regretVsRegret(N, u, u, cube, power4, T, 1, stSum1, regSum1, reg1, 0, stSum2, regSum2, reg2, False, hSet) #converges
doesBelongToHannanSet(N, q, u, u) #true
distFromHannanSet(N, q ,u, u, 1000000) #0

initialise(N, T)
q,d,hSet, dfactor = internalVsExternalRegret(N, u, u, id, id, T, 1, stSum1, regSum1, reg1, 0, stSum2, regSum2, hSet) #converges
doesBelongToHannanSet(N, q, u, u) #false
distFromHannanSet(N, q ,u, u, 1000000, 0.1) #0.008, 166984 points | e=0.5, 0.012, 500640 | e=0.01, 0.0086, 171842
getEuclideanDist(q, x2) #2.8 * e^-6

initialise(N, T)
q,d,hSet, dfactor = ficVsRegret(N, u, u, id, T, 0, stSum1, regSum1, reg1, 1, f1, f2, False, hSet, False) #converges to LL or RR
doesBelongToHannanSet(N, q, u, u) #true
distFromHannanSet(N, q ,u, u, 1000000) #0

initialise(N,T)
q,d,hSet, dfactor = regretVsRegretExternal(N, u, u, id, id, T, 0, stSum1, regSum1, 1, stSum2, regSum2, hSet) #converges to LL or RR
doesBelongToHannanSet(N, q, u, u) #false
distFromHannanSet(N, q, u, u, 1000000) #166263 points
getEuclideanDist(q,x2) #9.38 * e^-6

plt.plot(dfactor, label = "Error term")
plt.plot(d, label = "distance from H-set")
plt.legend(loc="upper right")
plt.title("Driving game \n internal regret matching (m=4) vs logistic fictitious play", fontsize=8)
txt = "$q_T$ when T = "+ str(T) + "\n" + getTable(q)
plt.text(650, 0.02, txt, style='italic',
        bbox={'facecolor': 'whitesmoke'}, fontsize = 8)
plt.xlabel("T")
plt.show()