import numpy as np
import matplotlib.pyplot as plt

from Games.Functions.training import train_ficVsRegret, train_gen_oneplayer, train_gen_bothplayers, train_ficVsGenRegret, train_ficVsRegret_asym, train_ficVsGenRegret_asym, train_gen_oneplayer_asym, train_gen_bothplayers_asym
from Games.Functions.training import train_logitVsRegret, train_logitVsRegret_asym
from Games.Functions.regret import train, train_generalised, getAverageStrategy, getStrategy, getGeneralisedStrategy, getAction
from Games.Functions.ficplay import train_fict
from Games.Functions.ficplay_logit import train_fict_logit

eps = 0.0034
def cube(x):
    return x**3

def power9(x):
    return x**9

def initialise(N = 3):
    global st1, st2, stSum1, stSum2, regSum1, regSum2, f1, f2
    st1 = np.zeros(N)
    stSum1 = np.zeros(N)
    regSum1 = np.zeros(N)

    st2 = np.zeros(N)
    stSum2 = np.zeros(N)
    regSum2 = np.zeros(N)

    f1 = np.zeros(N)
    f2 = np.zeros(N)
    
#Rock paper scissors
N = 3
u = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])

initialise(N)
train_ficVsRegret(N, 100000, st1, stSum1, regSum1, st2, f1, f2, u, np)

initialise(N)
train_ficVsGenRegret(N, 100000, st1, stSum1, regSum1, st2, f1, f2, cube, u, np)

initialise(N)
train_gen_oneplayer(N, 100000, st1, stSum1, regSum1, st2, stSum2, regSum2, cube, u, np)

initialise(N)
train_gen_bothplayers(N, 100000, st1, stSum1, regSum1, st2, stSum2, regSum2, power9, cube, u, np)

initialise(N)
train_logitVsRegret(N, 100000, st1, stSum1, regSum1, st2, f1, f2, u, np, eps)

#Driving game
N = 2
u = np.array([[1, -1], [-1, 1]])

initialise(N)
train_ficVsRegret(N, 100000, st1, stSum1, regSum1, st2, f1, f2, u, np)

initialise(N)
train_ficVsGenRegret(N, 100000, st1, stSum1, regSum1, st2, f1, f2, power9, u, np)

initialise(N)
a, b, hist1, hist2 = train_gen_oneplayer(N, 100000, st1, stSum1, regSum1, st2, stSum2, regSum2, cube, u, np)

initialise(N)
train_gen_bothplayers(N, 100000, st1, stSum1, regSum1, st2, stSum2, regSum2, power9, cube, u, np)

initialise(N)
train_logitVsRegret(N, 1000, st1, stSum1, regSum1, st2, f1, f2, u, np, eps)

fig = plt.figure()
ydata1 = hist1[:,1]
xdata1 = hist1[:,0]
ydata2 = hist2[:,1]
xdata2 = hist2[:,0]

plt.plot(xdata1, ydata1, 'green')
plt.plot(xdata2, ydata2, 'red')
plt.text(hist1[0,0], hist1[0,1],  'start' , size=10, zorder=1,  color='green')
plt.text(hist2[0,0], hist2[0,1],  'p2' , size=10, zorder=1,  color='blue')
plt.xlabel("Heads")
plt.ylabel("Tails")
plt.legend()
plt.show()

#Generalised rock paper scissors
N = 3
u = np.array([[0, 2, 1], [1, 0, 2], [2, 1, 0]])

initialise(N)
train_ficVsRegret(N, 100000, st1, stSum1, regSum1, st2, f1, f2, u, np)

initialise(N)
train_ficVsGenRegret(N, 100000, st1, stSum1, regSum1, st2, f1, f2, cube, u, np)

initialise(N)
train_gen_oneplayer(N, 100000, st1, stSum1, regSum1, st2, stSum2, regSum2, cube, u, np)

initialise(N)
train_gen_bothplayers(N, 100000, st1, stSum1, regSum1, st2, stSum2, regSum2, power9, cube, u, np)

initialise(N)
train_logitVsRegret(N, 100000, st1, stSum1, regSum1, st2, f1, f2, u, np, eps)

#Matching pennies
N = 2
u1 = np.array([[1, -1], [-1, 1]])
u2 = np.array([[-1, 1], [1, -1]])

initialise(N)
train_ficVsRegret_asym(N, 100000, st1, stSum1, regSum1, st2, f1, f2, u1, u2, np)

initialise(N)
train_ficVsGenRegret_asym(N, 100000, st1, stSum1, regSum1, st2, f1, f2, power9, u1, u2, np)

initialise(N)
a, b, hist1, hist2 = train_gen_oneplayer_asym(N, 100000, st1, stSum1, regSum1, st2, stSum2, regSum2, cube, u1, u2, np)

initialise(N)
train_gen_bothplayers_asym(N, 100000, st1, stSum1, regSum1, st2, stSum2, regSum2, power9, cube, u1, u2, np)

initialise(N)
train_logitVsRegret_asym(N, 100000, st1, stSum1, regSum1, st2, f1, f2, u1, u2, np, eps)

#Chicken
N = 2
u = np.array([[3, 0], [4, -1]])

initialise(N)
train_ficVsRegret(N, 100000, st1, stSum1, regSum1, st2, f1, f2, u, np)

initialise(N)
train_ficVsGenRegret(N, 100000, st1, stSum1, regSum1, st2, f1, f2, power9, u, np)

initialise(N)
a, b, hist1, hist2 = train_gen_oneplayer(N, 100000, st1, stSum1, regSum1, st2, stSum2, regSum2, cube, u, np)

initialise(N)
train_gen_bothplayers(N, 100000, st1, stSum1, regSum1, st2, stSum2, regSum2, power9, cube, u, np)

initialise(N)
train_logitVsRegret(N, 10000, st1, stSum1, regSum1, st2, f1, f2, u, np, eps)

#Bach or Stravinsky
N = 2
u1 = np.array([[1, 0], [0, 2]])
u2 = np.array([[2, 0], [0, 1]])

initialise(N)
train_ficVsRegret_asym(N, 100000, st1, stSum1, regSum1, st2, f1, f2, u1, u2, np)

initialise(N)
train_ficVsGenRegret_asym(N, 100000, st1, stSum1, regSum1, st2, f1, f2, power9, u1, u2, np)

initialise(N)
a, b, hist1, hist2 = train_gen_oneplayer_asym(N, 100000, st1, stSum1, regSum1, st2, stSum2, regSum2, cube, u1, u2, np)

initialise(N)
train_gen_bothplayers_asym(N, 100000, st1, stSum1, regSum1, st2, stSum2, regSum2, power9, cube, u1, u2, np)

initialise(N)
train_logitVsRegret_asym(N, 1000, st1, stSum1, regSum1, st2, f1, f2, u1, u2, np, eps)