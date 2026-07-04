from .rps import *

#when opponent also uses regret matching
st1 = np.zeros(N)
stSum1 = np.zeros(N)
regSum1 = np.zeros(N)

st2 = np.zeros(N)
stSum2 = np.zeros(N)
regSum2 = np.zeros(N)

def train_bothplayers(iter, strategy, strategySum, regretSum, opponentStrategy, oppStrategySum, oppRegretSum):
    
    opponentStrategy, oppStrategySum = getStrategy(opponentStrategy, oppStrategySum, oppRegretSum)
    for i in range(iter):
        strategy, strategySum, regretSum = train(1, strategy, strategySum, regretSum, opponentStrategy)
        opponentStrategy, oppStrategySum, oppRegretSum = train(1, opponentStrategy, oppStrategySum, oppRegretSum, strategy)
    
    myAvgStrategy = getAverageStrategy(strategySum)
    oppAvgStrategy = getAverageStrategy(oppStrategySum)

    return myAvgStrategy, oppAvgStrategy

train_bothplayers(10, st1, stSum1, regSum1, st2, stSum2, regSum2)