import numpy
from Games.Functions.regret import train, train_generalised, getAverageStrategy, getStrategy, getGeneralisedStrategy, getAction
from Games.Functions.ficplay import train_fict
from Games.Functions.ficplay_logit import train_fict_logit

#Player 1 uses Regret Matching while Player 2 uses Fictitious Play

def train_ficVsRegret(N, iter, strategy1, strategySum1, regretSum1, strategy2, frequency1, frequency2, utils, np):

    hist1 = np.zeros((iter, N))
    hist2 = np.zeros((iter, N))
    strategy2, oppStrategySum = getStrategy(N, strategy2, np.zeros(N), np.zeros(N))

    for i in range(iter):
        strategy1, strategySum1, regretSum1 = train(N, 1, strategy1, strategySum1, regretSum1, strategy2, utils)
        strategy2, frequency2, belief, frequency1 = train_fict(N, 1, strategy1, frequency1, frequency2, utils)
        hist1[i,:] = strategy1
        hist2[i,:] = strategy2

    avgStrategy1 = getAverageStrategy(N, strategySum1)
    avgStrategy2 = strategy2
    return avgStrategy1, avgStrategy2, belief, hist1, hist2

def train_ficVsGenRegret(N, iter, strategy1, strategySum1, regretSum1, strategy2, frequency1, frequency2, Lipschitz_fn, utils, np):

    hist1 = np.zeros((iter, N))
    hist2 = np.zeros((iter, N))
    strategy2, oppStrategySum = getStrategy(N, strategy2, np.zeros(N), np.zeros(N))

    for i in range(iter):
        strategy1, strategySum1, regretSum1 = train_generalised(N, 1, strategy1, strategySum1, regretSum1, strategy2, Lipschitz_fn, utils)
        strategy2, frequency2, belief, frequency1 = train_fict(N, 1, strategy1, frequency1, frequency2, utils)
        hist1[i,:] = strategy1
        hist2[i,:] = strategy2

    avgStrategy1 = getAverageStrategy(N, strategySum1)
    avgStrategy2 = strategy2
    return avgStrategy1, avgStrategy2, belief, hist1, hist2

# one player basic RM, another generalised.
def train_gen_oneplayer(N, iter, strategy, strategySum, regretSum, opponentStrategy, oppStrategySum, oppRegretSum, Lipschitz_fn, utils, np):
    
    hist1 = np.zeros((iter, N))
    hist2 = np.zeros((iter, N))
    opponentStrategy, oppStrategySum = getStrategy(N, opponentStrategy, oppStrategySum, oppRegretSum)
    for i in range(iter):
        strategy, strategySum, regretSum = train_generalised(N, 1, strategy, strategySum, regretSum, opponentStrategy, Lipschitz_fn, utils)
        opponentStrategy, oppStrategySum, oppRegretSum = train(N, 1, opponentStrategy, oppStrategySum, oppRegretSum, strategy, utils)
        hist1[i,:] = strategy
        hist2[i,:] = opponentStrategy

    myAvgStrategy = getAverageStrategy(N, strategySum)
    oppAvgStrategy = getAverageStrategy(N, oppStrategySum)

    return myAvgStrategy, oppAvgStrategy, hist1, hist2

def train_gen_bothplayers(N, iter, strategy, strategySum, regretSum, opponentStrategy, oppStrategySum, oppRegretSum, f1, f2, utils, np):

    opponentStrategy, oppStrategySum = getGeneralisedStrategy(N, opponentStrategy, oppStrategySum, oppRegretSum, f2)
    for i in range(iter):
        strategy, strategySum, regretSum = train_generalised(N, 1, strategy, strategySum, regretSum, opponentStrategy, f1, utils)
        opponentStrategy, oppStrategySum, oppRegretSum = train_generalised(N, 1, opponentStrategy, oppStrategySum, oppRegretSum, strategy, f2, utils)
    
    myAvgStrategy = getAverageStrategy(N, strategySum)
    oppAvgStrategy = getAverageStrategy(N, oppStrategySum)

    return myAvgStrategy, oppAvgStrategy


def train_ficVsRegret_asym(N, iter, strategy1, strategySum1, regretSum1, strategy2, frequency1, frequency2, utils1, utils2, np):

    hist1 = np.zeros((iter, N))
    hist2 = np.zeros((iter, N))
    strategy2, oppStrategySum = getStrategy(N, strategy2, np.zeros(N), np.zeros(N))

    for i in range(iter):
        strategy1, strategySum1, regretSum1 = train(N, 1, strategy1, strategySum1, regretSum1, strategy2, utils1)
        strategy2, frequency2, belief, frequency1 = train_fict(N, 1, strategy1, frequency1, frequency2, utils2)
        hist1[i,:] = strategy1
        hist2[i,:] = strategy2

    avgStrategy1 = getAverageStrategy(N, strategySum1)
    avgStrategy2 = strategy2
    return avgStrategy1, avgStrategy2, belief, hist1, hist2

def train_ficVsGenRegret_asym(N, iter, strategy1, strategySum1, regretSum1, strategy2, frequency1, frequency2, Lipschitz_fn, utils1, utils2, np):

    hist1 = np.zeros((iter, N))
    hist2 = np.zeros((iter, N))
    strategy2, oppStrategySum = getStrategy(N, strategy2, np.zeros(N), np.zeros(N))

    for i in range(iter):
        strategy1, strategySum1, regretSum1 = train_generalised(N, 1, strategy1, strategySum1, regretSum1, strategy2, Lipschitz_fn, utils1)
        strategy2, frequency2, belief, frequency1 = train_fict(N, 1, strategy1, frequency1, frequency2, utils2)
        hist1[i,:] = strategy1
        hist2[i,:] = strategy2

    avgStrategy1 = getAverageStrategy(N, strategySum1)
    avgStrategy2 = strategy2
    return avgStrategy1, avgStrategy2, belief, hist1, hist2

def train_gen_oneplayer_asym(N, iter, strategy, strategySum, regretSum, opponentStrategy, oppStrategySum, oppRegretSum, Lipschitz_fn, utils1, utils2, np):
    
    hist1 = np.zeros((iter, N))
    hist2 = np.zeros((iter, N))
    opponentStrategy, oppStrategySum = getStrategy(N, opponentStrategy, oppStrategySum, oppRegretSum)
    for i in range(iter):
        strategy, strategySum, regretSum = train_generalised(N, 1, strategy, strategySum, regretSum, opponentStrategy, Lipschitz_fn, utils1)
        opponentStrategy, oppStrategySum, oppRegretSum = train(N, 1, opponentStrategy, oppStrategySum, oppRegretSum, strategy, utils2)
        hist1[i,:] = strategy
        hist2[i,:] = opponentStrategy

    myAvgStrategy = getAverageStrategy(N, strategySum)
    oppAvgStrategy = getAverageStrategy(N, oppStrategySum)

    return myAvgStrategy, oppAvgStrategy, hist1, hist2

def train_gen_bothplayers_asym(N, iter, strategy, strategySum, regretSum, opponentStrategy, oppStrategySum, oppRegretSum, f1, f2, utils1, utils2, np):

    opponentStrategy, oppStrategySum = getGeneralisedStrategy(N, opponentStrategy, oppStrategySum, oppRegretSum, f2)
    for i in range(iter):
        strategy, strategySum, regretSum = train_generalised(N, 1, strategy, strategySum, regretSum, opponentStrategy, f1, utils1)
        opponentStrategy, oppStrategySum, oppRegretSum = train_generalised(N, 1, opponentStrategy, oppStrategySum, oppRegretSum, strategy, f2, utils2)
    
    myAvgStrategy = getAverageStrategy(N, strategySum)
    oppAvgStrategy = getAverageStrategy(N, oppStrategySum)

    return myAvgStrategy, oppAvgStrategy

#logit
def train_logitVsRegret(N, iter, strategy1, strategySum1, regretSum1, strategy2, frequency1, frequency2, utils, np, eps):

    hist1 = np.zeros((iter, N))
    hist2 = np.zeros((iter, N))
    strategy2, oppStrategySum = getStrategy(N, strategy2, np.zeros(N), np.zeros(N))

    for i in range(iter):
        strategy1, strategySum1, regretSum1 = train(N, 1, strategy1, strategySum1, regretSum1, strategy2, utils)
        strategy2, frequency2, belief, frequency1 = train_fict_logit(N, 1, strategy1, frequency1, frequency2, utils, eps)
        hist1[i,:] = strategy1
        hist2[i,:] = strategy2

    avgStrategy1 = getAverageStrategy(N, strategySum1)
    avgStrategy2 = strategy2
    return avgStrategy1, avgStrategy2, belief, hist1, hist2

def train_logitVsRegret_asym(N, iter, strategy1, strategySum1, regretSum1, strategy2, frequency1, frequency2, utils1, utils2, np, eps):

    hist1 = np.zeros((iter, N))
    hist2 = np.zeros((iter, N))
    strategy2, oppStrategySum = getStrategy(N, strategy2, np.zeros(N), np.zeros(N))

    for i in range(iter):
        strategy1, strategySum1, regretSum1 = train(N, 1, strategy1, strategySum1, regretSum1, strategy2, utils1)
        strategy2, frequency2, belief, frequency1 = train_fict_logit(N, 1, strategy1, frequency1, frequency2, utils2, eps)
        hist1[i,:] = strategy1
        hist2[i,:] = strategy2

    avgStrategy1 = getAverageStrategy(N, strategySum1)
    avgStrategy2 = strategy2
    return avgStrategy1, avgStrategy2, belief, hist1, hist2