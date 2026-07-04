from RockPaperScissors.Functions.rps import N, np, train, train_generalised, getAverageStrategy, getStrategy, getGeneralisedStrategy, getAction

def cube(x):
    return x**3

def power9(x):
    return x**9

#when opponent uses gen regret matching

def train_generalised_oneplayer(iter, strategy, strategySum, regretSum, opponentStrategy, oppStrategySum, oppRegretSum, Lipschitz_fn):
    
    opponentStrategy, oppStrategySum = getStrategy(opponentStrategy, oppStrategySum, oppRegretSum)
    for i in range(iter):
        strategy, strategySum, regretSum = train_generalised(1, strategy, strategySum, regretSum, opponentStrategy, Lipschitz_fn)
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

train_generalised_oneplayer(100000, st1, stSum1, regSum1, st2, stSum2, regSum2, cube)

train_generalised_oneplayer(80000, st1, stSum1, regSum1, st2, stSum2, regSum2, power9)

def train_generalised_bothplayers(iter, strategy, strategySum, regretSum, opponentStrategy, oppStrategySum, oppRegretSum, f1, f2):
    
    opponentStrategy, oppStrategySum = getGeneralisedStrategy(opponentStrategy, oppStrategySum, oppRegretSum, f2)
    for i in range(iter):
        strategy, strategySum, regretSum = train_generalised(1, strategy, strategySum, regretSum, opponentStrategy, f1)
        opponentStrategy, oppStrategySum, oppRegretSum = train_generalised(1, opponentStrategy, oppStrategySum, oppRegretSum, strategy, f2)
    
    myAvgStrategy = getAverageStrategy(strategySum)
    oppAvgStrategy = getAverageStrategy(oppStrategySum)

    return myAvgStrategy, oppAvgStrategy

st1 = np.zeros(N)
stSum1 = np.zeros(N)
regSum1 = np.zeros(N)

st2 = np.zeros(N)
stSum2 = np.zeros(N)
regSum2 = np.zeros(N)

train_generalised_bothplayers(100000, st1, stSum1, regSum1, st2, stSum2, regSum2, cube, power9)