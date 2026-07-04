import numpy as np
import matplotlib.pyplot as plt
from tabulate import tabulate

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

def initialise(N = 3, T=10000):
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


# Zero sum game with non-unique optimal strategies.
N = 3
u1 = np.array([[1, 1, 3], [1, 1, 0], [0, 2, -5]])
u2 = np.array([[-1, -1, 0], [-1, -1, -2], [-3, 0, 5]])

T = 100000

hSet = getHannanSet(N, u1, u2, 10, 10000)

x1 = np.array([[1, 0, 0],[0, 0, 0],[0, 0, 0]])
x2 = np.array([[1/2, 1/2, 0],[0, 0, 0],[0, 0, 0]])
x3 = np.array([[1/2, 0, 0],[1/2, 0, 0],[0, 0, 0]])
x4 = np.array([[2/3, 0, 0],[1/3, 0, 0],[0, 0, 0]])
x5 = np.array([[0.8, 0.2, 0],[0, 0, 0],[0, 0, 0]])
x6 = np.array([[0.7, 0.3, 0],[0, 0, 0],[0, 0, 0]])
x7 = np.array([[0.6, 0.4, 0],[0, 0, 0],[0, 0, 0]])
x8 = np.array([[0.9, 0.1, 0],[0, 0, 0],[0, 0, 0]])
x9 = np.array([[0.6, 0, 0],[0.4, 0, 0],[0, 0, 0]])
x10 = np.array([[0.7, 0, 0],[0.3, 0, 0],[0, 0, 0]])
x11 = np.array([[0.8, 0, 0],[0.2, 0, 0],[0, 0, 0]])
x12 = np.array([[0.9, 0, 0],[0.1, 0, 0],[0, 0, 0]])
x13 = np.array([[0.5, 0.2, 0],[0.3, 0, 0],[0, 0, 0]])
x14 = np.array([[0.0, 0.5, 0],[0.5, 0, 0],[0, 0, 0]])

doesBelongToHannanSet(N, x14, u1, u2) #true for x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14
hSet.append(x2.tolist())
hSet.append(x3.tolist())
hSet.append(x4.tolist())
hSet.append(x5.tolist())
hSet.append(x6.tolist())
hSet.append(x7.tolist())
hSet.append(x8.tolist())
hSet.append(x9.tolist())
hSet.append(x10.tolist())
hSet.append(x11.tolist())
hSet.append(x12.tolist())
hSet.append(x13.tolist())
hSet.append(x14.tolist())

initialise(N, T)
q,d,hSet, dfactor = ficVsRegret(N, u1, u2, id, T, 2, stSum1, regSum1, reg1, 1, f1, f2, False, hSet) #converges to pure NE
doesBelongToHannanSet(N, q, u1, u2) #true!

initialise(N, T)
q,d,hSet, dfactor = ficVsRegret(N, u1, u2, cube, T, 2, stSum1, regSum1, reg1, 2, f1, f2, False, hSet) #converges to pure NE
doesBelongToHannanSet(N, q, u1, u2) #true, but over longer T.

initialise(N, T)
q, d, hSet, dfactor = ficVsRegret(N, u1, u2, square, T, 0, stSum1, regSum1, reg1, 1, f1, f2, True, hSet, True, 0.0034) #close to x2
doesBelongToHannanSet(N, q, u1, u2) #false
getEuclideanDist(q,x2) #3.24 * e^-5

initialise(N, T)
q,d,hSet, dfactor = regretVsRegret(N, u1, u2, cube, power4, T, 0, stSum1, regSum1, reg1, 1, stSum2, regSum2, reg2, False, hSet) #sometimes close to pure NE
doesBelongToHannanSet(N, q, u1, u2) #sometimes true
#distFromHannanSet(N,q,u,u,100000) #doesn't work
getEuclideanDist(q,x1) #0

initialise(N, T)
q,d,hSet, dfactor = internalVsExternalRegret(N, u1, u2, id, id, T, 1, stSum1, regSum1, reg1, 1, stSum2, regSum2, hSet)# converges to any of the known points
doesBelongToHannanSet(N, q, u1, u2) #false
getEuclideanDist(q,x11) #1.65 * e^-5 when close to x1
getEuclideanDist(q,x2) #0.0006 when close to x2


initialise(N, T)
q,d,hSet, dfactor = ficVsRegret(N, u1, u2, id, T, 1, stSum1, regSum1, reg1, 0, f1, f2, False, hSet, False) #converges to x4, x1
doesBelongToHannanSet(N, q, u1, u2) #false
getEuclideanDist(q,x4) #0.07
getEuclideanDist(q,x1) #0.001


initialise(N,T)
q,d,hSet, dfactor = regretVsRegretExternal(N, u1, u2, id, id, T, 1, stSum1, regSum1, 2, stSum2, regSum2, hSet) #converges to x1, x3
doesBelongToHannanSet(N, q, u1, u2) #false
distFromHannanSet(N, q, u1, u2, 100000, 0.5) #0 points when e=0, 5432 when e=0.5
getEuclideanDist(q,x13) #1.67 * e^-5 

initialise(N,T)
q, d, hSet, dfactor = regretVsRegretSwap(N, u1, u2, id, id, T, 0, stSums1, regSums1, 0, stSums2, regSums2, hSet )
getEuclideanDist(q,x1)

initialise(N,T)
q, d, hSet, dfactor = regretSwapVsficPlay(N, u1, u2, id, T, 0, stSums1, regSums1, 0, f1, f2, hSet)
getEuclideanDist(q,x1)

plt.plot(dfactor, label = "Error term")
plt.plot(d, label = "distance from H-set")
plt.legend(loc="upper right")
plt.title("Game A \n internal regret matching (m=1) vs external regret matching", fontsize=8)
txt = "$q_T$ when T = "+ str(T) + "\n" + getTable(q)
plt.text(65000, 4.4, txt, style='italic',
        bbox={'facecolor': 'whitesmoke'}, fontsize = 8)
plt.xlabel("T")
plt.show()