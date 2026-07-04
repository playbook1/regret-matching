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


#Generalised rock paper scissors
N = 3
u = np.array([[0.5, 0, 1], [1, 0.5, 0], [0, 1, 0.5]])
T = 100000

x1 = np.array([[0,1/6,1/6],[1/6,0,1/6],[1/6,1/6,0]])
x2 = np.ones((3,3))/9
doesBelongToHannanSet(N, x2, u, u) #true for x1 and x2

hSet = getHannanSet(N, u, u, 10, 100000)
hSet.append(x1.tolist())
hSet.append(x2.tolist())

initialise(N, T)
q,d,hSet, dfactor = ficVsRegret(N, u, u, id, T, 0, stSum1, regSum1, reg1, 1, f1, f2, False, hSet) 
doesBelongToHannanSet(N, q, u, u) #true!

initialise(N, T)
q,d,hSet, dfactor = ficVsRegret(N, u, u, cube, T, 0, stSum1, regSum1, reg1, 1, f1, f2, False, hSet) 
doesBelongToHannanSet(N, q, u, u) #true, but over longer T.

initialise(N, T)
q,d,hSet, dfactor = ficVsRegret(N, u, u, square, T, 0, stSum1, regSum1, reg1, 1, f1, f2, True, hSet, True, 0.01) 
doesBelongToHannanSet(N, q, u, u) #true

initialise(N, T)
q,d,hSet, dfactor = regretVsRegret(N, u, u, square, power4, T, 0, stSum1, regSum1, reg1, 1, stSum2, regSum2, reg2, False, hSet) 
doesBelongToHannanSet(N, q, u, u) #false
distFromHannanSet(N,q,u,u,100000) #0.121
getEuclideanDist(q,x1) #0.37 

initialise(N, T)
q,d,hSet, dfactor = internalVsExternalRegret(N, u, u, id, id, T, 0, stSum1, regSum1, reg1, 1, stSum2, regSum2, hSet)
doesBelongToHannanSet(N, q, u, u) #false
distFromHannanSet(N, q, u, u, 100000) #0.133
getEuclideanDist(q,x1) #0.007

initialise(N, T)
q,d,hSet, dfactor = ficVsRegret(N, u, u, id, T, 0, stSum1, regSum1, reg1, 1, f1, f2, False, hSet, False) 
doesBelongToHannanSet(N, q, u, u) #false
distFromHannanSet(N, q ,u, u, 100000) #0.13
getEuclideanDist(q,x1) #0.021

initialise(N,T)
q,d,hSet, dfactor = regretVsRegretExternal(N, u, u, id, id, T, 0, stSum1, regSum1, 1, stSum2, regSum2, hSet) #random point
doesBelongToHannanSet(N, q, u, u) #false
distFromHannanSet(N, q, u, u, 1000000) #0.1, 43578 points
getEuclideanDist(q,x2) #closer to x1 than x2, 0.0034 from hSet

plt.plot(dfactor, label = "Error term")
plt.plot(d, label = "estimated distance from H-set")
plt.legend(loc="upper right")
plt.title("Shapley's game \n internal regret matching (m=2) vs internal regret matching (m=4) ", fontsize=8)
txt = "$q_T$ when T = "+ str(T) + "\n" + getTable(q)
plt.text(650000, 0.6, txt, style='italic',
        bbox={'facecolor': 'whitesmoke'}, fontsize = 8)
plt.xlabel("T")
plt.show()