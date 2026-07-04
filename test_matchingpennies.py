import numpy as np
import matplotlib.pyplot as plt

from Games.Functions.play import ficVsRegret, regretVsRegret, internalVsExternalRegret, regretVsRegretExternal
from Games.Functions.hannan import doesBelongToHannanSet, getEuclideanDist, getHannanSet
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

#Matching pennies (zero-sum)
N = 2
u1 = np.array([[1, -1], [-1, 1]])
u2 = np.array([[-1, 1], [1, -1]])
T = 100000

x = np.array([[1/4, 1/4], [1/4, 1/4]])
doesBelongToHannanSet(N, x, u1, u2) #true

hSet = getHannanSet(N, u1, u2, 10, 1000)
hSet.append(x.tolist())

initialise(N, T)
q , d, hSet, dfactor = ficVsRegret(N, u1, u2, id, T, 1, stSum1, regSum1, reg1, 1, f1, f2, False, hSet) #converges 1/4 on each combination
doesBelongToHannanSet(N, q, u1, u2) #false
getEuclideanDist(q,x) #0.013

initialise(N, T)
q, d, hSet, dfactor = ficVsRegret(N, u1, u2, power4, T, 1, stSum1, regSum1, reg1, 1, f1, f2, False, hSet) #(same as above)
doesBelongToHannanSet(N, q, u1, u2) #false
getEuclideanDist(q,x) #0.086

initialise(N, T)
q, d, hSet, dfactor = ficVsRegret(N, u1, u2, cube, T, 1, stSum1, regSum1, reg1, 1, f1, f2, True, hSet, True, 0.0034) # same as above
doesBelongToHannanSet(N, q, u1, u2) #false
getEuclideanDist(q,x) #0.098

initialise(N, T)
q, d, hSet, dfactor = regretVsRegret(N, u1, u2, square, power4, T, 1, stSum1, regSum1, reg1, 1, stSum2, regSum2, reg2, True, hSet) #same as above
doesBelongToHannanSet(N, q, u1, u2) #false
getEuclideanDist(q,x) #0.024

initialise(N, T)
q, d, hSet, dfactor = internalVsExternalRegret(N, u1, u2, id, id, T, 1, stSum1, regSum1, reg1, 1, stSum2, regSum2, hSet) #same as above
doesBelongToHannanSet(N, q, u1, u2) #false
getEuclideanDist(q,x) #0.005

initialise(N, T)
q, d, hSet, dfactor = ficVsRegret(N, u1, u2, id, T, 1, stSum1, regSum1, reg1, 1, f1, f2, False, hSet, False) #same as above
doesBelongToHannanSet(N, q, u1, u2)
getEuclideanDist(q,x) #0.003

initialise(N,T)
q, d, hSet, dfactor = regretVsRegretExternal(N, u1, u2, id, id, T, 0, stSum1, regSum1, 1, stSum2, regSum2, hSet) #converges
doesBelongToHannanSet(N, q, u1, u2) #false
getEuclideanDist(q,x) #0.0029



plt.plot(dfactor, label = "Error term")
plt.plot(d, label = "distance from H-set")
plt.legend(loc="upper right")
plt.title("Matching pennies \n internal regret matching (m=2) vs internal regret matching (m=4)", fontsize=8)
txt = "$q_T$ when T = "+ str(T) + "\n" + getTable(q)
plt.text(650000, 1.2, txt, style='italic',
        bbox={'facecolor': 'whitesmoke'}, fontsize = 8)
plt.xlabel("T")
plt.show()