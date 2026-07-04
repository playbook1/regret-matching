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

#Bach or Stravinsky
N = 2
u1 = np.array([[1, 0], [0, 2]])
u2 = np.array([[2, 0], [0, 1]])
T = 1000

x1 = np.array([[0,0],[0,1]])
x2 = np.array([[1,0],[0,0]])
hSet = getHannanSet(N, u1, u2, 100, 10000)
# hSet.append(x1.tolist())
# hSet.append(x2.tolist())

doesBelongToHannanSet(N, x2, u1, u2) #true

initialise(N, T)
q, d, hSet, dfactor = ficVsRegret(N, u1, u2, id, T, 0, stSum1, regSum1, reg1, 1, f1, f2, False, hSet) #converges to one of the pure NE
doesBelongToHannanSet(N, q, u1, u2) #true

initialise(N, T)
q, d, hSet, dfactor = ficVsRegret(N, u1, u2, cube, T, 1, stSum1, regSum1, reg1, 1, f1, f2, False, hSet) #(same as above)
doesBelongToHannanSet(N, q, u1, u2) #true

initialise(N, T)
q, d, hSet, dfactor = ficVsRegret(N, u1, u2, power4, T, 1, stSum1, regSum1, reg1, 1, f1, f2, True, hSet, True, 0.0034) # same as above
doesBelongToHannanSet(N, q, u1, u2) #true

initialise(N, T)
q, d, hSet, dfactor = regretVsRegret(N, u1, u2, cube, square, T, 1, stSum1, regSum1, reg1, 1, stSum2, regSum2, reg2, True, hSet) #same as above
doesBelongToHannanSet(N, q, u1, u2) #true

initialise(N, T)
q,d, hSet, dfactor = internalVsExternalRegret(N, u1, u2, id, id, T, 1, stSum1, regSum1, reg1, 0, stSum2, regSum2, hSet) #same as above
doesBelongToHannanSet(N, q, u1, u2) #false
#distFromHannanSet(N, q, u1, u2, 1000000, e=0.5) #0.16, 144470 | e=0.1 0.01 221961 | e=0.01 0.009 151473
getEuclideanDist(q,x1) #3.09 * e^-5 
getEuclideanDist(q,x2)

initialise(N, T)
q,d,hSet, dfactor = ficVsRegret(N, u1, u2, id, T, 0, stSum1, regSum1, reg1, 1, f1, f2, False, hSet, False) #converges to pure NE
doesBelongToHannanSet(N, q, u1, u2) #true

initialise(N,T)
q,d,hSet, dfactor = regretVsRegretExternal(N, u1, u2, id, id, T, 0, stSum1, regSum1, 1, stSum2, regSum2, hSet) #converges to pure NE
doesBelongToHannanSet(N, q, u1, u2) #false
distFromHannanSet(N, q, u1, u2, 1000000) #0.02, 144488
getEuclideanDist(q,x1) #2.5 * e^-5

plt.plot(dfactor, label = "Error term")
plt.plot(d, label = "distance from H-set")
plt.legend(loc="upper right")
plt.title("Bach or Stravinsky \n internal regret matching (m=3) vs fictitious play ", fontsize=8)
txt = "$q_T$ when T = "+ str(T) + "\n" + getTable(q)
plt.text(650, 0.4, txt, style='italic',
        bbox={'facecolor': 'whitesmoke'}, fontsize = 8)
plt.xlabel("T")
plt.show()