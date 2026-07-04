from RockPaperScissors.Functions.ficplay import train_fict
from RockPaperScissors.Functions.rps import N, np, train, getAverageStrategy, getStrategy
from mpl_toolkits import mplot3d
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt


#Player 1 uses Regret Matching while Player 2 uses Fictitious Play

def train_bothplayers(iter, strategy1, strategySum1, regretSum1, strategy2, frequency1, frequency2):

    for i in range(iter):
        strategy1, strategySum1, regretSum1 = train(1, strategy1, strategySum1, regretSum1, strategy2)
        strategy2, frequency2, belief, frequency1 = train_fict(1, strategy1, frequency1, frequency2)
        hist1[i,:] = strategy1
        hist2[i,:] = strategy2

    avgStrategy1 = getAverageStrategy(strategySum1)
    avgStrategy2 = strategy2

    return avgStrategy1, avgStrategy2, belief

st1 = np.zeros(N)
stSum1 = np.zeros(N)
regSum1 = np.zeros(N)

st2 = [1/3, 1/3, 1/3]
f1 = np.zeros(N)
f2 = np.zeros(N)

iter = 1000000
hist1 = np.zeros((iter, N))
hist2 = np.zeros((iter, N))
train_bothplayers(iter, st1, stSum1, regSum1, st2, f1, f2)



fig = plt.figure()
ax = fig.add_subplot(121, projection='3d')

# Data for a three-dimensional line
zdata1 = hist1[:,2]
ydata1 = hist1[:,1]
xdata1 = hist1[:,0]

zdata2 = hist2[:,2]
ydata2 = hist2[:,1]
xdata2 = hist2[:,0]

ax.plot3D(xdata1, ydata1, zdata1, 'green')
ax.plot3D(xdata2, ydata2, zdata2, 'red')
ax.text(hist1[0,0], hist1[0,1], hist1[0,2],  'p1' , size=10, zorder=1,  color='blue')
ax.text(hist2[0,0], hist2[0,1], hist2[0,2],  'p2' , size=10, zorder=1,  color='blue')
plt.show()
