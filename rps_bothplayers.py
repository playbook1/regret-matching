from RockPaperScissors.Functions.rps import N, np, train, getAverageStrategy, getStrategy

#when opponent also uses regret matching

def train_bothplayers(iter, strategy, strategySum, regretSum, opponentStrategy, oppStrategySum, oppRegretSum):
    
    opponentStrategy, oppStrategySum = getStrategy(opponentStrategy, oppStrategySum, oppRegretSum)
    for i in range(iter):
        strategy, strategySum, regretSum = train(1, strategy, strategySum, regretSum, opponentStrategy)
        opponentStrategy, oppStrategySum, oppRegretSum = train(1, opponentStrategy, oppStrategySum, oppRegretSum, strategy)
    
    myAvgStrategy = getAverageStrategy(strategySum)
    oppAvgStrategy = getAverageStrategy(oppStrategySum)

    return myAvgStrategy, oppAvgStrategy

st1 = np.zeros(N)
stSum1 = np.zeros(N)
regSum1 = np.zeros(N)

st2 = np.zeros(N)
stSum2 = np.zeros(N)
regSum2 = np.zeros(N)

train_bothplayers(100000, st1, stSum1, regSum1, st2, stSum2, regSum2)