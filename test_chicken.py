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

#Chicken
N = 2
#u = np.array([[3, 0], [4, -1]])
u = np.array([[0, 7], [2, 6]])

T = 1000
x = np.array([[0, 1/3], [1/3, 1/3]])
x1 = np.array([[0,1],[0,0]])
x2 = np.array([[0,0],[1,0]])
doesBelongToHannanSet(N, x, u, u) #true

hSet = getHannanSet(N, u, u, 100, 100000)
hSet.append(x.tolist())

initialise(N, T)
q,d,hSet, dfactor = ficVsRegret(N, u, u, id, T, 0, stSum1, regSum1, reg1, 1, f1, f2, False, hSet) #converges to Chicken-Dare or Dare-Chicken
doesBelongToHannanSet(N, q, u, u)


initialise(N, T)
q,d,hSet, dfactor = ficVsRegret(N, u, u, cube, T, 1, stSum1, regSum1, reg1, 0, f1, f2, False, hSet) #converges to NE (same as above)
doesBelongToHannanSet(N, q, u, u)


initialise(N, T)
q,d,hSet, dfactor = ficVsRegret(N, u, u, square, T, 1, stSum1, regSum1, reg1, 1, f1, f2, True, hSet, True, 0.034) # converges to NE
doesBelongToHannanSet(N, q, u, u) #true


initialise(N, T)
q,d,hSet, dfactor = regretVsRegret(N, u, u, cube, power4, T, 0, stSum1, regSum1, reg1, 0, stSum2, regSum2, reg2, False, hSet) #converges to NE
doesBelongToHannanSet(N, q, u, u) #true
distFromHannanSet(N, q ,u, u, 1000000)

initialise(N, T)
q,d,hSet, dfactor = internalVsExternalRegret(N, u, u, square, id, T, 1, stSum1, regSum1, reg1, 1, stSum2, regSum2, hSet) #close to convergence to NE
doesBelongToHannanSet(N, q, u, u) #false
distFromHannanSet(N, q, u, u, 1000000, ) #0.026, 144034 points |e=0.01 0.009, 151499 | e=0.1 0.0016, 221787
getEuclideanDist(q,x2) #7.48 e^-6

initialise(N, T)
q,d,hSet, dfactor = ficVsRegret(N, u, u, id, T, 1, stSum1, regSum1, reg1, 1, f1, f2, False, hSet, False) #converges to NE
doesBelongToHannanSet(N, q, u, u) #true

initialise(N,T)
q,d,hSet, dfactor = regretVsRegretExternal(N, u, u, id, id, T, 1, stSum1, regSum1, 1, stSum2, regSum2, hSet) #converges to NE
doesBelongToHannanSet(N, q, u, u) #false
distFromHannanSet(N, q, u, u, 100000, 0.5) #14469 when e = 0, 60672 when e=0.5
getEuclideanDist(q,x1) #e^-5

initialise(N,T)
q, d, hSet, dfactor = regretVsRegretSwap(N, u, u, id, id, T, 0, stSums1, regSums1, 0, stSums2, regSums2, hSet )
doesBelongToHannanSet(N, q, u, u)

initialise(N,T)
q, d, hSet, dfactor = regretSwapVsficPlay(N, u, u, id, T, 0, stSums1, regSums1, 0, f1, f2, hSet)
getEuclideanDist(q,x1)

plt.plot(dfactor, label = "Error term")
plt.plot(d, label = "distance from H-set")
plt.legend(loc="upper right")
plt.title("Chicken game \n external regret matching vs external regret matching", fontsize=8)
txt = "$q_T$ when T = "+ str(T) + "\n" + getTable(q)
plt.text(650, 0.12, txt, style='italic',
        bbox={'facecolor': 'whitesmoke'}, fontsize = 8)
plt.xlabel("T")
plt.show()