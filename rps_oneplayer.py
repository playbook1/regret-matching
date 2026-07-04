import numpy as np
import random as random
#from RockPaperScissors.Functions.rps import N, np, train, initialise, getAverageStrategy
from Games.Functions.regret_internal import np, train_internal, getAverageStrategy, getStrategy_internal, getAction

#when opponent mixed strategy is fixed

#st = np.zeros(N)
#stSum = np.zeros(N)
#regSum = np.zeros(N)
#oppSt = [0.4, 0.3, 0.3]

#st, stSum, regSum = train(10000, st, stSum, regSum, oppSt)
#avgSt = getAverageStrategy(stSum)
#print(avgSt)

#internal 
N = 3
T = 100000
st = np.zeros(N)
stSum = np.zeros(N)
regSum = np.zeros(N)
size = N*(N-1)
regrets = np.zeros(size)
oppSt = [0.4, 0.3, 0.3]
action = 0
#Rock paper scissors

u = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])

for i in range(T):
    st, stSum, regSum, regrets, action = train_internal(N, st, stSum, regSum, oppSt, u, i, action, regrets, T)
avgSt = getAverageStrategy(N, stSum)
print(avgSt)